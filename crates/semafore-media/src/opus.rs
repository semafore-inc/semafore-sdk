//! Opus audio through the reference libopus.
//!
//! One binary media frame carries exactly one Opus packet. A decoder turns packets into PCM at
//! the track's rate and conceals lost packets; an encoder cuts PCM into fixed-length packets.
//! Opus runs at 8, 12, 16, 24 or 48 kHz, mono or stereo.

use crate::pcm::{AudioFormat, AudioFrame};
use opus::{Application, Channels};

/// Sample rates Opus encodes and decodes at.
pub const OPUS_RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

/// Packet lengths the encoder produces. Opus also has 2.5 and 5 ms, too short for speech here.
pub const OPUS_FRAME_MS: [u32; 4] = [10, 20, 40, 60];

/// The longest Opus packet: 120 ms.
const MAX_PACKET_MS: u32 = 120;

/// Encoded packets never exceed this, per RFC 6716 at the rates used here.
const MAX_PACKET_BYTES: usize = 1_500;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum OpusError {
    #[error("Opus does not run at {0} Hz (use 8000, 12000, 16000, 24000 or 48000)")]
    Rate(u32),
    #[error("Opus takes 1 or 2 channels, not {0}")]
    Channels(u16),
    #[error("Opus packets here are 10, 20, 40 or 60 ms, not {0} ms")]
    FrameMs(u32),
    #[error("invalid Opus packet: {0}")]
    Packet(String),
    #[error("Opus encoder: {0}")]
    Encoder(String),
}

fn channels(n: u16) -> Result<Channels, OpusError> {
    match n {
        1 => Ok(Channels::Mono),
        2 => Ok(Channels::Stereo),
        _ => Err(OpusError::Channels(n)),
    }
}

/// Checks that `format` is one Opus can carry.
pub fn check_format(format: AudioFormat) -> Result<(), OpusError> {
    if !OPUS_RATES.contains(&format.sample_rate) {
        return Err(OpusError::Rate(format.sample_rate));
    }
    channels(format.channels).map(|_| ())
}

/// Decodes one track's packets in order.
pub struct OpusDecoder {
    format: AudioFormat,
    inner: opus::Decoder,
    /// Samples per channel in the last good packet: the length concealment assumes.
    last_samples: usize,
}

impl std::fmt::Debug for OpusDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpusDecoder")
            .field("format", &self.format)
            .field("last_samples", &self.last_samples)
            .finish_non_exhaustive()
    }
}

impl OpusDecoder {
    pub fn new(format: AudioFormat) -> Result<Self, OpusError> {
        check_format(format)?;
        let inner = opus::Decoder::new(format.sample_rate, channels(format.channels)?)
            .map_err(|e| OpusError::Packet(e.to_string()))?;
        Ok(Self {
            format,
            inner,
            // 20 ms until a packet says otherwise.
            last_samples: format.sample_rate as usize / 50,
        })
    }

    fn max_samples(&self) -> usize {
        (self.format.sample_rate * MAX_PACKET_MS / 1000) as usize
    }

    /// Decodes one packet. An empty or malformed packet is an error and changes nothing.
    pub fn decode(&mut self, packet: &[u8]) -> Result<AudioFrame, OpusError> {
        if packet.is_empty() {
            return Err(OpusError::Packet("empty packet".into()));
        }
        let ch = usize::from(self.format.channels);
        let mut out = vec![0i16; self.max_samples() * ch];
        let n = self
            .inner
            .decode(packet, &mut out, false)
            .map_err(|e| OpusError::Packet(e.to_string()))?;
        out.truncate(n * ch);
        self.last_samples = n;
        self.frame(out)
    }

    /// Stands in for one lost packet with libopus concealment, as long as the last good one.
    pub fn conceal(&mut self) -> Result<AudioFrame, OpusError> {
        let ch = usize::from(self.format.channels);
        let mut out = vec![0i16; self.last_samples * ch];
        // Packet loss concealment cannot fail for a valid length; fall back to silence.
        let n = self
            .inner
            .decode(&[], &mut out, false)
            .unwrap_or(self.last_samples);
        out.truncate(n * ch);
        self.frame(out)
    }

    fn frame(&self, samples: Vec<i16>) -> Result<AudioFrame, OpusError> {
        AudioFrame::new(self.format, samples).map_err(|e| OpusError::Packet(e.to_string()))
    }
}

/// Encodes PCM into packets of `frame_ms` each.
pub struct OpusEncoder {
    format: AudioFormat,
    inner: opus::Encoder,
    /// Samples per channel in one packet.
    frame_samples: usize,
    /// Interleaved samples waiting for a full packet.
    pending: Vec<i16>,
}

impl std::fmt::Debug for OpusEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpusEncoder")
            .field("format", &self.format)
            .field("frame_samples", &self.frame_samples)
            .field("pending", &self.pending.len())
            .finish_non_exhaustive()
    }
}

impl OpusEncoder {
    /// An encoder tuned for speech.
    pub fn new(format: AudioFormat, frame_ms: u32) -> Result<Self, OpusError> {
        check_format(format)?;
        if !OPUS_FRAME_MS.contains(&frame_ms) {
            return Err(OpusError::FrameMs(frame_ms));
        }
        let inner = opus::Encoder::new(
            format.sample_rate,
            channels(format.channels)?,
            Application::Voip,
        )
        .map_err(|e| OpusError::Encoder(e.to_string()))?;
        Ok(Self {
            format,
            inner,
            frame_samples: (format.sample_rate * frame_ms / 1000) as usize,
            pending: Vec::new(),
        })
    }

    /// Samples per channel in one packet.
    pub fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    /// Interleaved samples buffered toward the next packet.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Adds interleaved samples and returns every packet now complete.
    pub fn push(&mut self, samples: &[i16]) -> Result<Vec<Vec<u8>>, OpusError> {
        self.pending.extend_from_slice(samples);
        let size = self.frame_samples * usize::from(self.format.channels);
        let mut packets = Vec::new();
        while self.pending.len() >= size {
            let frame: Vec<i16> = self.pending.drain(..size).collect();
            packets.push(self.encode(&frame)?);
        }
        Ok(packets)
    }

    /// Pads what is buffered with silence to one last packet; `None` when nothing is buffered.
    pub fn flush(&mut self) -> Result<Option<Vec<u8>>, OpusError> {
        if self.pending.is_empty() {
            return Ok(None);
        }
        let size = self.frame_samples * usize::from(self.format.channels);
        let mut frame = std::mem::take(&mut self.pending);
        frame.resize(size, 0);
        self.encode(&frame).map(Some)
    }

    fn encode(&mut self, frame: &[i16]) -> Result<Vec<u8>, OpusError> {
        self.inner
            .encode_vec(frame, MAX_PACKET_BYTES)
            .map_err(|e| OpusError::Encoder(e.to_string()))
    }
}
