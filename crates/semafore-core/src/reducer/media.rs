//! Input media tracks in the reducer: opening and closing audio and camera tracks, speech
//! signals, barge-in, utterance turns, camera stills and media gaps.
//!
//! Signal processing runs outside the reducer (a per-track task in the runtime). Only its
//! conclusions arrive here as events, so every decision that touches generations, context or
//! the wire stays in the single writer.

use super::{Effect, SessionReducer};
use semafore_protocol::{
    AudioCodec, ErrorCode, FEATURE_AUDIO_INPUT, FEATURE_AUDIO_OPUS, FEATURE_VIDEO_INPUT, GapReason,
    ImageCodec, InputSpeech, InvalidationReason, OPUS_SAMPLE_RATES, ObservationGap, RetryScope,
    ServerMessage, SpeechState, TrackCodec, TrackOpen,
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

/// An open camera track, as handed to the runtime.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageTrack {
    pub track_id: String,
    pub binary_id: u16,
    pub codec: ImageCodec,
}

/// Per camera track sampling state.
#[derive(Clone, Debug, Default)]
pub(super) struct ImageRate {
    /// Highest sequence number seen.
    last_seq: u64,
    /// When the last still was accepted.
    last_accepted_ms: Option<u64>,
    /// First still dropped under the sampling budget since the last accepted one.
    dropped_from: Option<u64>,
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

    /// The open camera tracks.
    pub fn image_tracks(&self) -> impl Iterator<Item = &ImageTrack> {
        self.image_tracks.values()
    }

    pub(super) fn on_track_open(&mut self, open: TrackOpen) -> Value {
        if let TrackCodec::Image(codec) = open.codec {
            return self.on_image_track_open(open, codec);
        }
        if let Err(reason) = self.check_track(&open) {
            self.error(ErrorCode::InvalidTrack, &reason, RetryScope::None);
            return json!({"status": "rejected"});
        }
        let TrackCodec::Audio(codec) = open.codec else {
            return json!({"status": "rejected"});
        };
        let track = AudioTrack {
            track_id: open.track_id.clone(),
            binary_id: open.binary_id,
            codec,
            sample_rate: open.sample_rate,
            channels: open.channels,
        };
        self.audio_tracks.insert(open.track_id, track.clone());
        self.out.push(Effect::OpenAudioTrack(track));
        json!({"status": "opened"})
    }

    /// Checks shared by audio and camera tracks: the ID and `binary_id` are free.
    fn check_track_ids(&self, open: &TrackOpen) -> Result<(), String> {
        if open.track_id.is_empty() || open.track_id.len() > 64 {
            return Err("track_id must be 1 to 64 bytes".into());
        }
        if self.audio_tracks.contains_key(&open.track_id)
            || self.image_tracks.contains_key(&open.track_id)
        {
            return Err(format!("track `{}` is already open", open.track_id));
        }
        let in_use = self
            .audio_tracks
            .values()
            .map(|t| t.binary_id)
            .chain(self.image_tracks.values().map(|t| t.binary_id))
            .any(|id| id == open.binary_id);
        if in_use {
            return Err(format!("binary_id {} is in use", open.binary_id));
        }
        Ok(())
    }

    fn on_image_track_open(&mut self, open: TrackOpen, codec: ImageCodec) -> Value {
        let check = if self.cfg.features.iter().any(|f| f == FEATURE_VIDEO_INPUT) {
            self.check_track_ids(&open).and_then(|()| {
                let max = self.cfg.limits.max_image_tracks as usize;
                if self.image_tracks.len() >= max {
                    Err(format!("at most {max} camera tracks may be open"))
                } else if open.sample_rate != 0 || open.channels != 0 {
                    Err("camera tracks take no sample_rate or channels".into())
                } else {
                    Ok(())
                }
            })
        } else {
            Err("video.input was not negotiated".into())
        };
        if let Err(reason) = check {
            self.error(ErrorCode::InvalidTrack, &reason, RetryScope::None);
            return json!({"status": "rejected"});
        }
        let track = ImageTrack {
            track_id: open.track_id.clone(),
            binary_id: open.binary_id,
            codec,
        };
        self.image_rate.remove(&open.track_id);
        self.image_tracks.insert(open.track_id, track.clone());
        self.out.push(Effect::OpenImageTrack(track));
        json!({"status": "opened"})
    }

    /// A camera still arrived (its bytes are held by the runtime). Accepts at most
    /// `visual_samples_per_second` stills per track, with a quarter interval of slack for
    /// client timer jitter. An accepted still is committed as `obs.<track_id>` and kept
    /// ([`Effect::KeepImage`]); stills dropped under the budget are reported as one `overload`
    /// gap before the next accepted still. Sequence numbers that never arrived are `missing`.
    pub(super) fn on_image(
        &mut self,
        now_ms: u64,
        track_id: &str,
        seq: u64,
        captured_at_ms: u64,
        bytes: u64,
    ) {
        let Some(track) = self.image_tracks.get(track_id) else {
            return;
        };
        let codec = track.codec;
        let rate_per_s = u64::from(self.cfg.limits.visual_samples_per_second.max(1));
        let interval = 1000 / rate_per_s;
        let state = self.image_rate.entry(track_id.to_owned()).or_default();
        if seq <= state.last_seq {
            return;
        }
        let missing = (seq > state.last_seq + 1).then(|| (state.last_seq + 1, seq - 1));
        state.last_seq = seq;
        let due = state
            .last_accepted_ms
            .is_none_or(|last| now_ms.saturating_sub(last) >= interval - interval / 4);
        if !due {
            state.dropped_from.get_or_insert(seq);
            self.counters.dropped_images += 1;
            if let Some((from, to)) = missing {
                self.image_gap(track_id, from, to, GapReason::Missing);
            }
            return;
        }
        state.last_accepted_ms = Some(now_ms);
        let dropped = state.dropped_from.take();
        // Report in sequence order: overload drops precede a later missing range.
        match (dropped, missing) {
            (Some(from), Some((m_from, m_to))) => {
                self.image_gap(track_id, from, m_from - 1, GapReason::Overload);
                self.image_gap(track_id, m_from, m_to, GapReason::Missing);
            }
            (Some(from), None) => self.image_gap(track_id, from, seq - 1, GapReason::Overload),
            (None, Some((from, to))) => self.image_gap(track_id, from, to, GapReason::Missing),
            (None, None) => {}
        }
        let value = json!({
            "track_seq": seq,
            "captured_at": captured_at_ms,
            "data": {"kind": "image", "codec": codec.as_str(), "bytes": bytes},
        });
        self.out.push(Effect::KeepImage {
            track_id: track_id.to_owned(),
            seq,
        });
        self.commit(format!("obs.{track_id}"), value);
    }

    fn image_gap(&mut self, track_id: &str, from_seq: u64, to_seq: u64, reason: GapReason) {
        if to_seq < from_seq {
            return;
        }
        self.counters.gaps_reported += 1;
        self.send(ServerMessage::ObservationGap(ObservationGap {
            track_id: track_id.to_owned(),
            from_seq,
            to_seq,
            reason,
        }));
    }

    fn check_track(&self, open: &TrackOpen) -> Result<(), String> {
        if !self.cfg.features.iter().any(|f| f == FEATURE_AUDIO_INPUT) {
            return Err("audio.input was not negotiated".into());
        }
        self.check_track_ids(open)?;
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
        if open.codec == TrackCodec::Audio(AudioCodec::Opus) {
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
        if self.image_tracks.remove(track_id).is_some() {
            self.image_rate.remove(track_id);
            self.out.push(Effect::CloseImageTrack {
                track_id: track_id.to_owned(),
            });
            return json!({"status": "closed"});
        }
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
