//! Spoken output (`audio.output`): fencing synthesized audio and framing it for the client.
//!
//! Each text chunk (`output.delta` with `chunk_seq` N) is spoken by the runtime's speech model,
//! and its audio returns here as [`Event::OutputAudio`](super::Event::OutputAudio) frames for
//! chunk N. The reducer applies the same egress fence as for text: audio of a closed generation
//! or another output is dropped. It also checks that audio arrives in chunk order and only for
//! chunks already sent, so `chunk_seq` means the same thing in the playback ledger whether the
//! client counts text or audio.

use super::{Effect, SessionReducer};
use semafore_protocol::binary::{OutputAudioFrame, encode_output};

/// Spoken output of the current generation.
#[derive(Clone, Debug)]
pub(super) struct Speaking {
    pub(super) output_id: String,
    pub(super) generation: u64,
    /// Text chunks sent so far.
    pub(super) text_through: u64,
    /// Chunks whose last audio frame was sent.
    pub(super) audio_through: u64,
    /// The text of the output is complete.
    pub(super) text_done: bool,
}

impl Speaking {
    /// Audio is still owed for sent text, or more text may come.
    pub(super) fn pending(&self) -> bool {
        !self.text_done || self.audio_through < self.text_through
    }
}

impl SessionReducer {
    pub(super) fn on_output_audio(
        &mut self,
        output_id: &str,
        generation: u64,
        chunk_seq: u64,
        last: bool,
        payload: &[u8],
    ) {
        let current = self.generation;
        let Some(format) = self.audio_output.clone() else {
            self.counters.fenced_audio += 1;
            return;
        };
        let Some(s) = self.speaking.as_mut().filter(|s| {
            s.output_id == output_id && s.generation == generation && generation == current
        }) else {
            self.counters.fenced_audio += 1;
            return;
        };
        // Audio follows its text, one chunk after another.
        if chunk_seq != s.audio_through + 1 || chunk_seq > s.text_through {
            self.counters.fenced_audio += 1;
            return;
        }
        if last {
            s.audio_through = chunk_seq;
        }
        self.audio_seq = self.audio_seq.checked_add(1).unwrap_or(1);
        let frame = OutputAudioFrame {
            binary_id: format.binary_id,
            seq: self.audio_seq,
            generation,
            chunk_seq,
            last_in_chunk: last,
            payload,
        };
        self.out.push(Effect::SendMedia(encode_output(&frame)));
    }
}
