//! Binary media frames on the WebSocket profile: input audio (`audio.input`, kind 1), output
//! audio (`audio.output`, kind 2, see [`OutputAudioFrame`]), camera stills (`video.input`,
//! kind 3, see [`ImageFrame`]) and world-model frames (`world.stream`, kind 4, see
//! [`WorldFrame`]).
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

/// Kind byte of an image frame (client to runtime, with `video.input`).
pub const KIND_IMAGE: u8 = 3;
/// Header length of an image frame.
pub const IMAGE_HEADER_LEN: usize = 16;

/// A camera still. Its header is 16 bytes, big-endian:
///
/// | Bytes | Field |
/// |---|---|
/// | 0 | kind: `3` = image |
/// | 1 | reserved, must be `0` |
/// | 2..4 | `binary_id` from `track.open` |
/// | 4..8 | track sequence number, starting at 1 |
/// | 8..16 | capture time in milliseconds on the client's clock for this track |
///
/// The payload is one complete image in the track's codec (JPEG, PNG or WebP).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageFrame<'a> {
    pub binary_id: u16,
    pub seq: u32,
    pub captured_at_ms: u64,
    pub payload: &'a [u8],
}

/// The kind byte of a binary frame, if it has one.
pub fn kind(bytes: &[u8]) -> Option<u8> {
    bytes.first().copied()
}

/// Parses an image frame.
pub fn decode_image(bytes: &[u8]) -> Result<ImageFrame<'_>, BinaryError> {
    if bytes.len() < IMAGE_HEADER_LEN {
        return Err(BinaryError::Short);
    }
    if bytes[0] != KIND_IMAGE {
        return Err(BinaryError::Kind(bytes[0]));
    }
    if bytes[1] != 0 {
        return Err(BinaryError::Reserved);
    }
    let seq = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if seq == 0 {
        return Err(BinaryError::ZeroSeq);
    }
    let mut at = [0u8; 8];
    at.copy_from_slice(&bytes[8..16]);
    Ok(ImageFrame {
        binary_id: u16::from_be_bytes([bytes[2], bytes[3]]),
        seq,
        captured_at_ms: u64::from_be_bytes(at),
        payload: &bytes[IMAGE_HEADER_LEN..],
    })
}

/// Builds an image frame.
pub fn encode_image(frame: &ImageFrame<'_>) -> Vec<u8> {
    let mut out = Vec::with_capacity(IMAGE_HEADER_LEN + frame.payload.len());
    out.push(KIND_IMAGE);
    out.push(0);
    out.extend_from_slice(&frame.binary_id.to_be_bytes());
    out.extend_from_slice(&frame.seq.to_be_bytes());
    out.extend_from_slice(&frame.captured_at_ms.to_be_bytes());
    out.extend_from_slice(frame.payload);
    out
}

/// Kind byte of a world frame (runtime to client, with `world.stream`).
pub const KIND_WORLD: u8 = 4;
/// Header length of a world frame.
pub const WORLD_HEADER_LEN: usize = 36;

/// A frame generated by the session's world model. Its header is 36 bytes, big-endian:
///
/// | Bytes | Field |
/// |---|---|
/// | 0 | kind: `4` = world frame |
/// | 1 | reserved, must be `0` |
/// | 2..4 | `binary_id` from `runtime.welcome` `world` |
/// | 4..12 | episode, from 1; a `reset` starts the next one |
/// | 12..20 | frame sequence number within the episode, from 1, counting dropped frames |
/// | 20..28 | `action_seq` of the newest action the frame reflects, `0` if none |
/// | 28..36 | model time of the frame since the episode began, in milliseconds |
///
/// The payload is one frame in the announced codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldFrame<'a> {
    pub binary_id: u16,
    pub episode: u64,
    pub seq: u64,
    pub action_seq: Option<u64>,
    pub pts_ms: u64,
    pub payload: &'a [u8],
}

/// Parses a world frame.
pub fn decode_world(bytes: &[u8]) -> Result<WorldFrame<'_>, BinaryError> {
    if bytes.len() < WORLD_HEADER_LEN {
        return Err(BinaryError::Short);
    }
    if bytes[0] != KIND_WORLD {
        return Err(BinaryError::Kind(bytes[0]));
    }
    if bytes[1] != 0 {
        return Err(BinaryError::Reserved);
    }
    let u64_at = |i: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&bytes[i..i + 8]);
        u64::from_be_bytes(b)
    };
    let seq = u64_at(12);
    if seq == 0 {
        return Err(BinaryError::ZeroSeq);
    }
    let action_seq = u64_at(20);
    Ok(WorldFrame {
        binary_id: u16::from_be_bytes([bytes[2], bytes[3]]),
        episode: u64_at(4),
        seq,
        action_seq: (action_seq != 0).then_some(action_seq),
        pts_ms: u64_at(28),
        payload: &bytes[WORLD_HEADER_LEN..],
    })
}

/// Builds a world frame.
pub fn encode_world(frame: &WorldFrame<'_>) -> Vec<u8> {
    let mut out = Vec::with_capacity(WORLD_HEADER_LEN + frame.payload.len());
    out.push(KIND_WORLD);
    out.push(0);
    out.extend_from_slice(&frame.binary_id.to_be_bytes());
    out.extend_from_slice(&frame.episode.to_be_bytes());
    out.extend_from_slice(&frame.seq.to_be_bytes());
    out.extend_from_slice(&frame.action_seq.unwrap_or(0).to_be_bytes());
    out.extend_from_slice(&frame.pts_ms.to_be_bytes());
    out.extend_from_slice(frame.payload);
    out
}

#[cfg(test)]
mod world_tests {
    use super::*;

    #[test]
    fn world_frame_round_trips() {
        for action_seq in [None, Some(9)] {
            let frame = WorldFrame {
                binary_id: 2,
                episode: 3,
                seq: 70_000,
                action_seq,
                pts_ms: 4_567,
                payload: &[1, 2, 3],
            };
            let bytes = encode_world(&frame);
            assert_eq!(bytes.len(), WORLD_HEADER_LEN + 3);
            assert_eq!(kind(&bytes), Some(KIND_WORLD));
            assert_eq!(decode_world(&bytes), Ok(frame));
        }
    }

    #[test]
    fn world_frame_refusals() {
        let ok = encode_world(&WorldFrame {
            binary_id: 1,
            episode: 1,
            seq: 1,
            action_seq: None,
            pts_ms: 0,
            payload: b"",
        });
        assert_eq!(decode_world(&ok[..35]), Err(BinaryError::Short));
        let mut wrong = ok.clone();
        wrong[0] = KIND_IMAGE;
        assert_eq!(decode_world(&wrong), Err(BinaryError::Kind(KIND_IMAGE)));
        let mut reserved = ok.clone();
        reserved[1] = 1;
        assert_eq!(decode_world(&reserved), Err(BinaryError::Reserved));
        let mut zero = ok;
        zero[12..20].copy_from_slice(&0u64.to_be_bytes());
        assert_eq!(decode_world(&zero), Err(BinaryError::ZeroSeq));
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn image_frame_round_trips() {
        let frame = ImageFrame {
            binary_id: 7,
            seq: 3,
            captured_at_ms: 1_234_567_890_123,
            payload: &[0xFF, 0xD8, 0xFF, 0xE0, 1, 2],
        };
        let bytes = encode_image(&frame);
        assert_eq!(bytes.len(), IMAGE_HEADER_LEN + 6);
        assert_eq!(kind(&bytes), Some(KIND_IMAGE));
        assert_eq!(decode_image(&bytes), Ok(frame));
    }

    #[test]
    fn image_frame_refusals() {
        let ok = encode_image(&ImageFrame {
            binary_id: 1,
            seq: 1,
            captured_at_ms: 0,
            payload: b"x",
        });
        assert_eq!(decode_image(&ok[..15]), Err(BinaryError::Short));
        let mut wrong = ok.clone();
        wrong[0] = KIND_AUDIO;
        assert_eq!(decode_image(&wrong), Err(BinaryError::Kind(KIND_AUDIO)));
        let mut reserved = ok.clone();
        reserved[1] = 1;
        assert_eq!(decode_image(&reserved), Err(BinaryError::Reserved));
        let mut zero = ok;
        zero[4..8].copy_from_slice(&0u32.to_be_bytes());
        assert_eq!(decode_image(&zero), Err(BinaryError::ZeroSeq));
    }
}
