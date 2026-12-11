//! Spoken output (`audio.output`): one speaker task per output generation.
//!
//! The driver hands each sent text chunk to its generation's speaker, which synthesizes the
//! chunks one after another with the agent's [`SpeechModel`] and cuts the audio into frames.
//! Frames return to the reducer as [`Event::OutputAudio`], where the egress fence drops audio of
//! a closed generation; cancelling the generation also stops synthesis.
//!
//! Every chunk ends with exactly one frame marked last, even when synthesis produced nothing or
//! failed, so the client can always tell that a chunk's audio is complete.

use crate::audio::{ANALYSIS_RATE, EchoTap};
use semafore_core::protocol::binary::decode_output;
use semafore_core::protocol::{AudioCodec, AudioOutputFormat};
use semafore_core::reducer::Event;
use semafore_media::opus::{OPUS_FRAME_MS, OpusDecoder, OpusEncoder};
use semafore_media::pcm::{AudioFormat, f32_to_i16};
use semafore_media::resample::Resampler;
use semafore_media::segment::SegmentConfig;
use semafore_models::{SpeechModel, SpeechRequest};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Header bytes of an output audio frame.
const HEADER: usize = semafore_core::protocol::binary::OUTPUT_HEADER_LEN;

/// Tunables for spoken output.
#[derive(Clone, Debug)]
pub struct SpeechOptions {
    /// Audio per output frame. Capped so a frame fits the control frame limit.
    pub frame_ms: u32,
    /// Where streamed text is cut into spoken chunks.
    pub segment: SegmentConfig,
    /// Voice passed to the speech model; `None` uses the model's default.
    pub voice: Option<String>,
    /// Output audio frames buffered for the client before new ones are dropped.
    pub queue: usize,
}

impl Default for SpeechOptions {
    fn default() -> Self {
        Self {
            frame_ms: 40,
            segment: SegmentConfig::default(),
            voice: None,
            queue: 1024,
        }
    }
}

/// How spoken output is cut and encoded for this session's negotiated format.
#[derive(Clone, Debug)]
pub(crate) struct OutputPlan {
    pub codec: AudioCodec,
    /// Rate the speech model produces.
    pub source_rate: u32,
    /// Rate on the wire (the announced `sample_rate`).
    pub rate: u32,
    /// Samples per output frame (PCM) or packet (Opus).
    pub frame_samples: usize,
    pub frame_ms: u32,
}

impl OutputPlan {
    /// Frames fit the control frame limit; Opus packets use the nearest Opus length.
    pub fn new(
        opts: &SpeechOptions,
        source_rate: u32,
        format: &AudioOutputFormat,
        max_frame_bytes: usize,
    ) -> Self {
        let frame_ms = match format.codec {
            AudioCodec::PcmS16le => opts.frame_ms,
            AudioCodec::Opus => nearest_opus_frame(opts.frame_ms),
        };
        let wanted = (format.sample_rate as usize * frame_ms as usize / 1000).max(1);
        let frame_samples = match format.codec {
            AudioCodec::PcmS16le => {
                let fits = max_frame_bytes.saturating_sub(HEADER) / 2;
                wanted.min(fits.max(1))
            }
            AudioCodec::Opus => wanted,
        };
        Self {
            codec: format.codec,
            source_rate,
            rate: format.sample_rate,
            frame_samples,
            frame_ms,
        }
    }

    pub(crate) fn encoder(&self) -> Result<OutputEncoder, String> {
        let resampler =
            (self.source_rate != self.rate).then(|| Resampler::new(self.source_rate, self.rate));
        let codec = match self.codec {
            AudioCodec::PcmS16le => Codec::Pcm(Vec::new()),
            AudioCodec::Opus => {
                let format = AudioFormat {
                    sample_rate: self.rate,
                    channels: 1,
                };
                Codec::Opus(OpusEncoder::new(format, self.frame_ms).map_err(|e| e.to_string())?)
            }
        };
        Ok(OutputEncoder {
            resampler,
            codec,
            frame_samples: self.frame_samples,
        })
    }
}

fn nearest_opus_frame(ms: u32) -> u32 {
    OPUS_FRAME_MS
        .into_iter()
        .min_by_key(|&f| f.abs_diff(ms))
        .unwrap_or(20)
}

/// Cuts a generation's speech into frame payloads in the wire codec.
pub(crate) struct OutputEncoder {
    resampler: Option<Resampler>,
    codec: Codec,
    frame_samples: usize,
}

enum Codec {
    /// Samples waiting for a full frame.
    Pcm(Vec<i16>),
    Opus(OpusEncoder),
}

impl OutputEncoder {
    /// Adds model samples and returns every complete frame payload.
    pub(crate) fn push(&mut self, samples: &[i16]) -> Vec<Vec<u8>> {
        let samples = match &mut self.resampler {
            Some(r) => {
                let f: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 32768.0).collect();
                f32_to_i16(&r.process(&f))
            }
            None => samples.to_vec(),
        };
        match &mut self.codec {
            Codec::Pcm(pending) => {
                pending.extend(samples);
                let mut out = Vec::new();
                while pending.len() >= self.frame_samples {
                    out.push(pcm_bytes(
                        &pending.drain(..self.frame_samples).collect::<Vec<_>>(),
                    ));
                }
                out
            }
            Codec::Opus(enc) => enc.push(&samples).unwrap_or_else(|e| {
                tracing::warn!(error = %e, "opus encoding failed; audio dropped");
                Vec::new()
            }),
        }
    }

    /// Ends a chunk: the partial frame left over, if any (Opus pads it with silence).
    pub(crate) fn finish(&mut self) -> Option<Vec<u8>> {
        match &mut self.codec {
            Codec::Pcm(pending) => {
                (!pending.is_empty()).then(|| pcm_bytes(&std::mem::take(pending)))
            }
            Codec::Opus(enc) => enc.flush().unwrap_or_else(|e| {
                tracing::warn!(error = %e, "opus encoding failed; audio dropped");
                None
            }),
        }
    }
}

fn pcm_bytes(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

/// One text chunk to speak.
pub(crate) struct SpeakJob {
    pub chunk_seq: u64,
    pub text: String,
}

pub(crate) struct Speaker {
    pub session_id: String,
    pub speech: Arc<dyn SpeechModel>,
    pub inbox: mpsc::Sender<Event>,
    pub output_id: String,
    pub generation: u64,
    pub plan: OutputPlan,
    pub voice: Option<String>,
    /// The generation's token: fires when the output is interrupted or superseded.
    pub cancel: CancellationToken,
}

impl Speaker {
    pub async fn run(self, mut jobs: mpsc::UnboundedReceiver<SpeakJob>) {
        // Without an encoder every chunk still ends, with no audio.
        let mut encoder = match self.plan.encoder() {
            Ok(e) => Some(e),
            Err(e) => {
                tracing::warn!(error = %e, "speech output encoder failed; replies are silent");
                None
            }
        };
        loop {
            let job = tokio::select! {
                biased;
                _ = self.cancel.cancelled() => return,
                j = jobs.recv() => j,
            };
            let Some(job) = job else { return };
            if !self.speak(encoder.as_mut(), job).await {
                return;
            }
        }
    }

    /// Speaks one chunk. Returns false once the session or generation is gone.
    async fn speak(&self, mut encoder: Option<&mut OutputEncoder>, job: SpeakJob) -> bool {
        // Hold the newest frame back while more may come, so the frame marked last is never
        // followed by another frame of the same chunk.
        let mut held: Option<Vec<u8>> = None;
        if !job.text.trim().is_empty() && encoder.is_some() {
            let (tx, mut rx) = mpsc::channel::<Vec<i16>>(16);
            let request = SpeechRequest {
                text: job.text,
                voice: self.voice.clone(),
                context: Some(semafore_models::ProviderContext {
                    session_id: self.session_id.clone(),
                    generation: Some(self.generation),
                    output_id: Some(self.output_id.clone()),
                }),
            };
            let synth = tokio::spawn(self.speech.synthesize(request, tx, self.cancel.clone()));
            while let Some(piece) = rx.recv().await {
                let frames = encoder.as_mut().map_or_else(Vec::new, |e| e.push(&piece));
                for frame in frames {
                    if let Some(ready) = held.replace(frame)
                        && !self.send(job.chunk_seq, false, ready).await
                    {
                        synth.abort();
                        return false;
                    }
                }
            }
            match synth.await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => tracing::warn!(
                    chunk_seq = job.chunk_seq,
                    error = %e,
                    "speech synthesis failed; the chunk ends early"
                ),
                Err(e) => tracing::warn!(error = %e, "speech task ended"),
            }
        }
        if self.cancel.is_cancelled() {
            return false;
        }
        let tail = encoder.and_then(OutputEncoder::finish);
        let mut frames: Vec<Vec<u8>> = held.into_iter().chain(tail).collect();
        let last = frames.pop().unwrap_or_default();
        for frame in frames {
            if !self.send(job.chunk_seq, false, frame).await {
                return false;
            }
        }
        self.send(job.chunk_seq, true, last).await
    }

    async fn send(&self, chunk_seq: u64, last: bool, payload: Vec<u8>) -> bool {
        let event = Event::OutputAudio {
            output_id: self.output_id.clone(),
            generation: self.generation,
            chunk_seq,
            last,
            payload,
        };
        !self.cancel.is_cancelled() && self.inbox.send(event).await.is_ok()
    }
}

/// Places sent output audio on the session clock where the client should play it: right after
/// the audio before it, or now if the client has run dry. The echo tap reads it from there.
pub(crate) struct Playout {
    pub tap: EchoTap,
    /// Decodes what the client will hear, codec artifacts included.
    decoder: Option<OpusDecoder>,
    resampler: Resampler,
    rate: u32,
    /// Session sample index where the next sent audio starts playing.
    next: u64,
}

/// Reference audio kept behind the present: the longest echo delay plus the filter, with room.
const REFERENCE_HISTORY_SECONDS: u64 = 2;

impl Playout {
    pub fn new(tap: EchoTap, format: &AudioOutputFormat) -> Self {
        let decoder = match format.codec {
            AudioCodec::PcmS16le => None,
            AudioCodec::Opus => OpusDecoder::new(AudioFormat {
                sample_rate: format.sample_rate,
                channels: 1,
            })
            .ok(),
        };
        Self {
            resampler: Resampler::new(format.sample_rate, ANALYSIS_RATE),
            decoder,
            tap,
            rate: format.sample_rate,
            next: 0,
        }
    }

    pub fn sent(&mut self, frame: &[u8]) {
        let Ok(f) = decode_output(frame) else { return };
        if f.payload.is_empty() {
            return;
        }
        let pcm: Vec<i16> = match &mut self.decoder {
            None => f
                .payload
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes([b[0], b[1]]))
                .collect(),
            Some(d) => match d.decode(f.payload) {
                Ok(frame) => frame.samples().to_vec(),
                Err(_) => return,
            },
        };
        let samples: Vec<f32> = pcm.iter().map(|&s| f32::from(s) / 32768.0).collect();
        let resampled = self.resampler.process(&samples);
        let now = self.tap.now_index();
        let start = self.next.max(now);
        self.next = start + resampled.len() as u64;
        let mut reference = self.tap.lock();
        reference.write(start, &resampled);
        reference
            .prune_before(now.saturating_sub(REFERENCE_HISTORY_SECONDS * u64::from(ANALYSIS_RATE)));
    }

    /// The client stops playing an invalidated output: drop what was queued after now.
    pub fn interrupted(&mut self) {
        let now = self.tap.now_index();
        self.tap.lock().clear_from(now);
        self.next = now;
        self.resampler = Resampler::new(self.rate, ANALYSIS_RATE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use semafore_core::protocol::binary::{OutputAudioFrame, encode_output};
    use std::time::Duration;

    fn frame(samples: usize) -> Vec<u8> {
        let pcm: Vec<u8> = (0..samples).flat_map(|_| 8000i16.to_le_bytes()).collect();
        encode_output(&OutputAudioFrame {
            binary_id: 1,
            seq: 1,
            generation: 1,
            chunk_seq: 1,
            last_in_chunk: false,
            payload: &pcm,
        })
    }

    #[tokio::test(start_paused = true)]
    async fn playout_queues_audio_and_drops_it_when_interrupted() {
        let tap = EchoTap::new(tokio::time::Instant::now());
        let format = AudioOutputFormat {
            binary_id: 1,
            codec: AudioCodec::PcmS16le,
            sample_rate: ANALYSIS_RATE,
            channels: 1,
        };
        let mut playout = Playout::new(tap.clone(), &format);
        // Two seconds sent at once play back to back from now.
        playout.sent(&frame(16_000));
        playout.sent(&frame(16_000));
        assert_eq!(tap.lock().end(), Some(32_000));
        tokio::time::advance(Duration::from_millis(500)).await;
        playout.interrupted();
        let now = tap.now_index();
        assert_eq!(now, 8_000);
        let reference = tap.lock();
        assert!(reference.read(now - 10, 10).iter().all(|&s| s > 0.0));
        assert!(reference.read(now, 24_000).iter().all(|&s| s == 0.0));
        drop(reference);
        // New audio starts at the interruption, not after the dropped queue.
        playout.sent(&frame(1_600));
        assert_eq!(tap.lock().end(), Some(now + 1_600));
    }
}
