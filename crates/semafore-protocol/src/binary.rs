//! Binary media frames on the WebSocket profile: input audio (`audio.input`, kind 1) and output
//! audio (`audio.output`, kind 2, see [`OutputAudioFrame`]).
//!
//! Every input frame is an 8-byte big-endian header followed by the payload:
//!
//! | Bytes | Field |
//! |---|---|
//! | 0 | kind: `1` = audio |
//! | 1 | reserved, must be `0` |
//! | 2..4 | `binary_id` from `track.open` |
//! | 4..8 | track sequence number, starting at 1 |
//!
//! An audio payload is the track's codec data, for `pcm_s16le` a whole number of
//! interleaved sample frames.

pub const HEADER_LEN: usize = 8;
pub const KIND_AUDIO: u8 = 1;

/// A decoded binary media frame borrowing its payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaFrame<'a> {
    pub binary_id: u16,
    pub seq: u32,
    pub payload: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BinaryError {
    #[error("binary frame shorter than its {HEADER_LEN}-byte header")]
    Short,
    #[error("unknown binary frame kind {0}")]
    Kind(u8),
    #[error("reserved header byte must be 0")]
    Reserved,
    #[error("sequence numbers start at 1")]
    ZeroSeq,
}

/// Parses an audio frame.
pub fn decode(bytes: &[u8]) -> Result<MediaFrame<'_>, BinaryError> {
    if bytes.len() < HEADER_LEN {
        return Err(BinaryError::Short);
    }
    if bytes[0] != KIND_AUDIO {
        return Err(BinaryError::Kind(bytes[0]));
    }
    if bytes[1] != 0 {
        return Err(BinaryError::Reserved);
    }
    let seq = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if seq == 0 {
        return Err(BinaryError::ZeroSeq);
    }
    Ok(MediaFrame {
        binary_id: u16::from_be_bytes([bytes[2], bytes[3]]),
        seq,
        payload: &bytes[HEADER_LEN..],
    })
}

/// Builds an audio frame.
pub fn encode(binary_id: u16, seq: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.push(KIND_AUDIO);
    out.push(0);
    out.extend_from_slice(&binary_id.to_be_bytes());
    out.extend_from_slice(&seq.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Kind byte of an output audio frame (runtime to client, with `audio.output`).
pub const KIND_OUTPUT_AUDIO: u8 = 2;
/// Header length of an output audio frame.
pub const OUTPUT_HEADER_LEN: usize = 24;
/// Flag bit: this frame is the last one of its chunk. Every chunk ends with exactly one such
/// frame, possibly with an empty payload, so a client knows when a chunk's audio is complete.
pub const FLAG_LAST_IN_CHUNK: u8 = 1;

/// An output audio frame. Its header is 24 bytes, big-endian:
///
/// | Bytes | Field |
/// |---|---|
/// | 0 | kind: `2` = output audio |
/// | 1 | flags: bit 0 = last frame of the chunk; other bits are 0 |
/// | 2..4 | `binary_id` from `runtime.welcome` `audio_output` |
/// | 4..8 | frame sequence number on the output track, starting at 1 |
/// | 8..16 | output generation |
/// | 16..24 | `chunk_seq` of the `output.delta` whose text this audio speaks |
///
/// The header names its generation and chunk, so a client can match audio to text even though
/// binary and JSON frames are not ordered with respect to each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputAudioFrame<'a> {
    pub binary_id: u16,
    pub seq: u32,
    pub generation: u64,
    pub chunk_seq: u64,
    pub last_in_chunk: bool,
    pub payload: &'a [u8],
}

/// Parses an output audio frame.
pub fn decode_output(bytes: &[u8]) -> Result<OutputAudioFrame<'_>, BinaryError> {
    if bytes.len() < OUTPUT_HEADER_LEN {
        return Err(BinaryError::Short);
    }
    if bytes[0] != KIND_OUTPUT_AUDIO {
        return Err(BinaryError::Kind(bytes[0]));
    }
    if bytes[1] & !FLAG_LAST_IN_CHUNK != 0 {
        return Err(BinaryError::Reserved);
    }
    let seq = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if seq == 0 {
        return Err(BinaryError::ZeroSeq);
    }
    let u64_at = |i: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&bytes[i..i + 8]);
        u64::from_be_bytes(b)
    };
    Ok(OutputAudioFrame {
        binary_id: u16::from_be_bytes([bytes[2], bytes[3]]),
        seq,
        generation: u64_at(8),
        chunk_seq: u64_at(16),
        last_in_chunk: bytes[1] & FLAG_LAST_IN_CHUNK != 0,
        payload: &bytes[OUTPUT_HEADER_LEN..],
    })
}

/// Builds an output audio frame.
pub fn encode_output(frame: &OutputAudioFrame<'_>) -> Vec<u8> {
    let mut out = Vec::with_capacity(OUTPUT_HEADER_LEN + frame.payload.len());
    out.push(KIND_OUTPUT_AUDIO);
    out.push(if frame.last_in_chunk {
        FLAG_LAST_IN_CHUNK
    } else {
        0
    });
    out.extend_from_slice(&frame.binary_id.to_be_bytes());
    out.extend_from_slice(&frame.seq.to_be_bytes());
    out.extend_from_slice(&frame.generation.to_be_bytes());
    out.extend_from_slice(&frame.chunk_seq.to_be_bytes());
    out.extend_from_slice(frame.payload);
    out
}
