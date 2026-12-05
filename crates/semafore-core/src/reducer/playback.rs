//! The playback ledger (`playback.ack`): the played prefix of the current output.

use super::SessionReducer;
use semafore_protocol::{ErrorCode, PlaybackAck, RetryScope};
use serde_json::{Value, json};

/// Playout of the current generation's output, tracked when `playback.ack` is negotiated.
///
/// It outlives `active_output`: a completed output can still be playing when the user
/// interrupts, and only the played prefix belongs in history.
#[derive(Clone, Debug)]
pub(super) struct Playback {
    pub(super) output_id: String,
    pub(super) generation: u64,
    pub(super) sent_through: u64,
    pub(super) played_through: u64,
}

impl Playback {
    pub(super) fn unplayed(&self) -> bool {
        self.played_through < self.sent_through
    }
}

impl SessionReducer {
    pub(super) fn on_playback_ack(&mut self, ack: &PlaybackAck) -> Value {
        if !self.playback_enabled {
            self.error(
                ErrorCode::InvalidPlaybackAck,
                "playback.ack was not negotiated",
                RetryScope::None,
            );
            return json!({"status": "rejected"});
        }
        // Acks for a closed generation arrive after its invalidation fixed the heard prefix.
        let Some(p) = self
            .playback
            .as_mut()
            .filter(|p| p.output_id == ack.output_id && p.generation == ack.generation)
        else {
            return json!({"status": "stale", "generation": self.generation});
        };
        let contiguous = ack.chunk_start_seq == p.played_through + 1;
        if !contiguous
            || ack.chunk_end_seq < ack.chunk_start_seq
            || ack.chunk_end_seq > p.sent_through
        {
            let message = format!(
                "playback.ack {}..={} must start at {} and end by {}",
                ack.chunk_start_seq,
                ack.chunk_end_seq,
                p.played_through + 1,
                p.sent_through
            );
            self.error(ErrorCode::InvalidPlaybackAck, &message, RetryScope::None);
            return json!({"status": "rejected"});
        }
        p.played_through = ack.chunk_end_seq;
        json!({"status": "applied", "played_through": p.played_through})
    }
}
