//! Input media tracks in the reducer: opening and closing audio tracks, speech signals,
//! barge-in, utterance turns and media gaps.
//!
//! Signal processing runs outside the reducer (a per-track task in the runtime). Only its
//! conclusions arrive here as events, so every decision that touches generations, context or
//! the wire stays in the single writer.

use super::{Effect, SessionReducer};
use semafore_protocol::{
    AudioCodec, ErrorCode, FEATURE_AUDIO_INPUT, FEATURE_AUDIO_OPUS, GapReason, InputSpeech,
    InvalidationReason, OPUS_SAMPLE_RATES, ObservationGap, RetryScope, ServerMessage, SpeechState,
    TrackOpen,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Accepted input sample rates, in Hz.
const SAMPLE_RATES: std::ops::RangeInclusive<u32> = 8_000..=48_000;

/// An open input audio track, as handed to the runtime's media task.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioTrack {
    pub track_id: String,
    pub binary_id: u16,
    pub codec: AudioCodec,
    pub sample_rate: u32,
    pub channels: u16,
}

/// What speech detection concluded, in microseconds of the track's audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpeechSignal {
    Started {
        start_us: u64,
    },
    /// The user spoke over the agent long enough to interrupt it.
    BargeIn {
        start_us: u64,
    },
    Ended {
        start_us: u64,
        end_us: u64,
    },
}

impl SessionReducer {
    /// The open input audio tracks.
    pub fn audio_tracks(&self) -> impl Iterator<Item = &AudioTrack> {
        self.audio_tracks.values()
    }

    pub(super) fn on_track_open(&mut self, open: TrackOpen) -> Value {
        if let Err(reason) = self.check_track(&open) {
            self.error(ErrorCode::InvalidTrack, &reason, RetryScope::None);
            return json!({"status": "rejected"});
        }
        let track = AudioTrack {
            track_id: open.track_id.clone(),
            binary_id: open.binary_id,
            codec: open.codec,
            sample_rate: open.sample_rate,
            channels: open.channels,
        };
        self.audio_tracks.insert(open.track_id, track.clone());
        self.out.push(Effect::OpenAudioTrack(track));
        json!({"status": "opened"})
    }

    fn check_track(&self, open: &TrackOpen) -> Result<(), String> {
        if !self.cfg.features.iter().any(|f| f == FEATURE_AUDIO_INPUT) {
            return Err("audio.input was not negotiated".into());
        }
        if open.track_id.is_empty() || open.track_id.len() > 64 {
            return Err("track_id must be 1 to 64 bytes".into());
        }
        if self.audio_tracks.contains_key(&open.track_id) {
            return Err(format!("track `{}` is already open", open.track_id));
        }
        if self
            .audio_tracks
            .values()
            .any(|t| t.binary_id == open.binary_id)
        {
            return Err(format!("binary_id {} is in use", open.binary_id));
        }
        let max = self.cfg.limits.max_audio_tracks as usize;
        if self.audio_tracks.len() >= max {
            return Err(format!("at most {max} audio tracks may be open"));
        }
        if !SAMPLE_RATES.contains(&open.sample_rate) {
            return Err(format!(
                "sample_rate {} is outside {}..={} Hz",
                open.sample_rate,
                SAMPLE_RATES.start(),
                SAMPLE_RATES.end()
            ));
        }
        if !(1..=2).contains(&open.channels) {
            return Err(format!("channels {} must be 1 or 2", open.channels));
        }
        if open.codec == AudioCodec::Opus {
            if !self.cfg.features.iter().any(|f| f == FEATURE_AUDIO_OPUS) {
                return Err("codec opus needs audio.opus".into());
            }
            if !OPUS_SAMPLE_RATES.contains(&open.sample_rate) {
                return Err(format!(
                    "opus runs at 8000, 12000, 16000, 24000 or 48000 Hz, not {}",
                    open.sample_rate
                ));
            }
        }
        Ok(())
    }

    pub(super) fn on_track_close(&mut self, track_id: &str) -> Value {
        if self.audio_tracks.remove(track_id).is_none() {
            self.error(ErrorCode::InvalidTrack, "no such track", RetryScope::None);
            return json!({"status": "unknown_track"});
        }
        self.out.push(Effect::CloseAudioTrack {
            track_id: track_id.to_owned(),
        });
        json!({"status": "closed"})
    }

    pub(super) fn on_speech(&mut self, track_id: &str, signal: SpeechSignal) {
        // A signal can race a track.close; the closed track's conclusions no longer count.
        if !self.audio_tracks.contains_key(track_id) {
            return;
        }
        let (state, start_us, end_us) = match signal {
            SpeechSignal::Started { start_us } => (SpeechState::Started, start_us, None),
            SpeechSignal::Ended { start_us, end_us } => {
                (SpeechState::Ended, start_us, Some(end_us))
            }
            SpeechSignal::BargeIn { .. } => {
                if self.output_live() {
                    self.advance_generation(Some(InvalidationReason::BargeIn));
                }
                return;
            }
        };
        self.send(ServerMessage::InputSpeech(InputSpeech {
            track_id: track_id.to_owned(),
            state,
            start_us,
            end_us,
        }));
    }

    pub(super) fn on_utterance(
        &mut self,
        track_id: &str,
        text: String,
        start_us: u64,
        end_us: u64,
    ) {
        if !self.audio_tracks.contains_key(track_id) || text.trim().is_empty() {
            return;
        }
        let value = json!({
            "data": {"kind": "text", "text": text},
            "speech": {"start_us": start_us, "end_us": end_us},
        });
        self.commit(format!("obs.{track_id}"), value);
        self.new_turn();
    }

    /// A turn heard directly by a realtime model: `obs.<track>` holds `{"kind": "audio"}`.
    pub(super) fn on_audio_turn(&mut self, track_id: &str, start_us: u64, end_us: u64) {
        if !self.audio_tracks.contains_key(track_id) || end_us <= start_us {
            return;
        }
        let value = json!({
            "data": {"kind": "audio"},
            "speech": {"start_us": start_us, "end_us": end_us},
        });
        self.commit(format!("obs.{track_id}"), value);
        self.new_turn();
    }

    pub(super) fn on_media_gap(
        &mut self,
        track_id: String,
        from_seq: u64,
        to_seq: u64,
        reason: GapReason,
    ) {
        if !self.audio_tracks.contains_key(&track_id) || to_seq < from_seq {
            return;
        }
        self.counters.gaps_reported += 1;
        self.send(ServerMessage::ObservationGap(ObservationGap {
            track_id,
            from_seq,
            to_seq,
            reason,
        }));
    }
}
