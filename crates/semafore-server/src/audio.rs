//! Input audio processing: one task per open audio track.
//!
//! Binary frames arrive in sequence order or not at all; the task restores order with a jitter
//! window, decodes PCM, resamples to the detector rate, scores speech and runs turn detection.
//! Only conclusions reach the reducer: `Speech` signals (start, barge-in, end), `MediaGap`s and,
//! after the agent's transcriber returns text, an `Utterance` that starts a user turn.
//!
//! Time on a track is audio received: a lost frame is reported as a gap and does not advance
//! the track clock, because the sender's frame duration is not known for frames never seen.
//!
//! When the session also speaks (`audio.output`), the agent's voice may come back through the
//! client's microphone. Each track then removes it with an [`EchoCanceller`] before speech
//! detection, using the session's [`EchoTap`]: the output audio placed where the client is
//! expected to play it. The first microphone audio anchors the track's samples to the session
//! clock; the canceller searches the remaining delay.

use crate::hooks::{AgentHooks, SessionHandle};
use semafore_core::protocol::{AudioCodec, ErrorCode, GapReason};
use semafore_core::reducer::{AudioTrack, Event, SpeechSignal};
use semafore_media::aec::{EchoCanceller, EchoConfig, ReferenceBuffer};
use semafore_media::jitter::{JitterBuffer, Released};
use semafore_media::opus::OpusDecoder;
use semafore_media::pcm::{AudioFormat, AudioFrame, f32_to_i16};
use semafore_media::resample::Resampler;
use semafore_media::turn::{TurnConfig, TurnDetector, TurnEvent};
use semafore_media::vad::{EnergyVad, EnergyVadConfig, Vad, VadFramer};
use semafore_models::RealtimeCommand;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

/// Rate speech detection and utterances run at.
pub const ANALYSIS_RATE: u32 = 16_000;

/// Tunables for input audio tracks.
#[derive(Clone, Debug)]
pub struct AudioOptions {
    /// Speech detector for every input track.
    pub vad: VadChoice,
    pub turn: TurnConfig,
    /// Frames the jitter window waits for a missing one.
    pub jitter_window: usize,
    /// Audio kept before the detected speech start, for the transcriber.
    pub preroll_ms: u32,
    /// Binary frames queued per track before new ones are dropped.
    pub queue: usize,
    /// Echo cancellation against spoken output; `None` turns it off. Used only when the session
    /// speaks.
    pub echo: Option<EchoConfig>,
}

impl Default for AudioOptions {
    fn default() -> Self {
        Self {
            vad: VadChoice::Energy(EnergyVadConfig {
                sample_rate: ANALYSIS_RATE,
                ..EnergyVadConfig::default()
            }),
            turn: TurnConfig::default(),
            jitter_window: 8,
            preroll_ms: 300,
            queue: 256,
            echo: Some(EchoConfig {
                sample_rate: ANALYSIS_RATE,
                ..EchoConfig::default()
            }),
        }
    }
}

impl AudioOptions {
    /// Detects speech with Silero. Silero briefly scores the onset of any new sound as speech
    /// (about 150 ms), so a turn needs 250 ms of speech, as in Silero's reference settings.
    #[cfg(feature = "silero")]
    pub fn with_silero(mut self, model: semafore_media::silero::SileroModel) -> Self {
        self.vad = VadChoice::Silero(model);
        self.turn.min_speech_us = self.turn.min_speech_us.max(SILERO_MIN_SPEECH_US);
        self
    }
}

/// Shortest speech that opens a turn with Silero.
#[cfg(feature = "silero")]
const SILERO_MIN_SPEECH_US: u64 = 250_000;

/// Which speech detector input tracks use. Detection runs at [`ANALYSIS_RATE`].
#[derive(Clone, Debug)]
pub enum VadChoice {
    /// Adaptive energy detector: needs no model, but takes any steady sound for speech.
    Energy(EnergyVadConfig),
    /// Silero VAD: tells speech from other sound. One loaded model serves every track.
    #[cfg(feature = "silero")]
    Silero(semafore_media::silero::SileroModel),
}

impl VadChoice {
    fn detector(&self) -> Box<dyn Vad> {
        match self {
            Self::Energy(cfg) => Box::new(EnergyVad::new(cfg.clone())),
            #[cfg(feature = "silero")]
            Self::Silero(model) => Box::new(model.detector()),
        }
    }
}

/// One binary media frame from the transport.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaPacket {
    pub binary_id: u16,
    pub seq: u32,
    pub payload: Vec<u8>,
}

/// A detected utterance handed to [`AgentHooks::transcribe`].
#[derive(Clone, Debug, PartialEq)]
pub struct Utterance {
    pub track_id: String,
    /// Always [`ANALYSIS_RATE`], mono.
    pub sample_rate: u32,
    /// Speech plus up to `preroll_ms` before it.
    pub samples: Vec<i16>,
    /// Speech start and end on the track clock, in microseconds.
    pub start_us: u64,
    pub end_us: u64,
}

/// The session's spoken output on the session clock, at [`ANALYSIS_RATE`].
#[derive(Clone)]
pub(crate) struct EchoTap {
    pub reference: Arc<Mutex<ReferenceBuffer>>,
    pub started: Instant,
}

impl EchoTap {
    pub fn new(started: Instant) -> Self {
        Self {
            reference: Arc::new(Mutex::new(ReferenceBuffer::default())),
            started,
        }
    }

    /// The current session time as an analysis-rate sample index.
    pub fn now_index(&self) -> u64 {
        let us = self.started.elapsed().as_micros();
        u64::try_from(us * u128::from(ANALYSIS_RATE) / 1_000_000).unwrap_or(u64::MAX)
    }

    pub fn lock(&self) -> std::sync::MutexGuard<'_, ReferenceBuffer> {
        self.reference.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub(crate) struct TrackTask {
    pub track: AudioTrack,
    pub opts: AudioOptions,
    pub inbox: mpsc::Sender<Event>,
    /// Whether output is live, kept current by the driver. Gates barge-in.
    pub live: Arc<AtomicBool>,
    pub hooks: Arc<dyn AgentHooks>,
    pub handle: SessionHandle,
    pub cancel: CancellationToken,
    /// Spoken output to cancel, when the session speaks.
    pub echo: Option<EchoTap>,
    /// With a realtime model, utterances go to it as audio instead of to the transcriber.
    pub realtime: Option<RealtimeSink>,
}

/// Where a realtime session takes user audio.
#[derive(Clone)]
pub(crate) struct RealtimeSink {
    pub commands: mpsc::Sender<RealtimeCommand>,
    /// The model's input rate.
    pub rate: u32,
}

impl TrackTask {
    /// Runs until the track closes (the sender is dropped) or the session ends. Closing a
    /// track discards frames still waiting in the jitter window and any open turn: the
    /// reducer has already forgotten the track, so later conclusions would not count.
    pub async fn run(self, mut packets: mpsc::Receiver<MediaPacket>) {
        let mut state = match TrackState::new(&self.track, &self.opts, self.echo.is_some()) {
            Ok(state) => state,
            Err(e) => {
                let reject = Event::Reject {
                    code: ErrorCode::InvalidTrack,
                    message: format!("track `{}`: {e}", self.track.track_id),
                };
                let _ = self.inbox.send(reject).await;
                return;
            }
        };
        loop {
            let packet = tokio::select! {
                biased;
                _ = self.cancel.cancelled() => return,
                p = packets.recv() => p,
            };
            let Some(packet) = packet else { return };
            let (_, released) = state.jitter.push(u64::from(packet.seq), packet.payload);
            for r in released {
                self.release(&mut state, r).await;
            }
        }
    }

    async fn release(&self, state: &mut TrackState, released: Released<Vec<u8>>) {
        match released {
            Released::Gap { from, to } => {
                let gap = Event::MediaGap {
                    track_id: self.track.track_id.clone(),
                    from_seq: from,
                    to_seq: to,
                    reason: GapReason::Missing,
                };
                let _ = self.inbox.send(gap).await;
                // Fill short gaps so the track keeps time with the session clock (which echo
                // cancellation relies on); Opus conceals, PCM gets silence.
                let missing = to.saturating_sub(from).saturating_add(1);
                if missing <= MAX_CONCEALED_FRAMES {
                    for _ in 0..missing {
                        if let Ok(frame) = state.decoder.conceal() {
                            self.process(state, &frame).await;
                        }
                    }
                }
            }
            Released::Item { item, .. } => match state.decoder.decode(&item) {
                Ok(frame) => self.process(state, &frame).await,
                Err(e) => {
                    let reject = Event::Reject {
                        code: ErrorCode::InvalidTrack,
                        message: format!("track `{}`: {e}", self.track.track_id),
                    };
                    let _ = self.inbox.send(reject).await;
                }
            },
        }
    }

    async fn process(&self, state: &mut TrackState, frame: &AudioFrame) {
        let mono = state.resampler.process(&frame.to_mono_f32());
        let mono = self.cancel_echo(state, mono);
        state.buffer.extend(&mono);
        for scored in state.framer.push(&mono) {
            let duration_us = scored.samples as u64 * 1_000_000 / u64::from(ANALYSIS_RATE);
            state
                .detector
                .set_agent_speaking(self.live.load(Ordering::Acquire));
            for event in state.detector.push(scored.probability, duration_us) {
                self.on_turn_event(state, event).await;
            }
            if !state.detector.in_turn() {
                // Speech may have begun without opening a turn yet (onset shorter than the
                // minimum), so keep the onset allowance on top of the pre-roll.
                state.buffer.keep_last(state.idle_keep);
            }
        }
        state.buffer.keep_last(state.max_buffer);
    }

    /// Removes the agent's own voice. Track samples map to the session clock from the first
    /// audio on: sample `p` was heard at `anchor + p`.
    fn cancel_echo(&self, state: &mut TrackState, mono: Vec<f32>) -> Vec<f32> {
        let (Some(tap), Some(echo)) = (&self.echo, state.echo.as_mut()) else {
            return mono;
        };
        let n = mono.len() as u64;
        let anchor = *echo
            .anchor
            .get_or_insert_with(|| tap.now_index().saturating_sub(n));
        let reference = tap.lock().read(anchor + echo.position, mono.len());
        echo.position += n;
        echo.canceller.process(&mono, &reference)
    }

    async fn on_turn_event(&self, state: &mut TrackState, event: TurnEvent) {
        let signal = match event {
            TurnEvent::SpeechStarted { at_us } => SpeechSignal::Started { start_us: at_us },
            TurnEvent::BargeIn { at_us } => SpeechSignal::BargeIn { start_us: at_us },
            TurnEvent::SpeechEnded {
                start_us, end_us, ..
            } => {
                if let Some(sink) = &self.realtime {
                    let samples = self.utterance(state, start_us, end_us);
                    let ended = Event::Speech {
                        track_id: self.track.track_id.clone(),
                        signal: SpeechSignal::Ended { start_us, end_us },
                    };
                    let _ = self.inbox.send(ended).await;
                    return self.hear(sink, samples, start_us, end_us).await;
                }
                self.transcribe(state, start_us, end_us);
                SpeechSignal::Ended { start_us, end_us }
            }
        };
        let event = Event::Speech {
            track_id: self.track.track_id.clone(),
            signal,
        };
        let _ = self.inbox.send(event).await;
    }

    /// The utterance as analysis-rate samples, pre-roll included.
    fn utterance(&self, state: &TrackState, start_us: u64, end_us: u64) -> Vec<f32> {
        let from = us_to_samples(start_us).saturating_sub(state.preroll as u64);
        state.buffer.range(from, us_to_samples(end_us))
    }

    /// Gives the utterance to the realtime model, then starts the turn that answers it. The
    /// audio is queued on the model's connection before the turn's reply is requested.
    async fn hear(&self, sink: &RealtimeSink, mut samples: Vec<f32>, start_us: u64, end_us: u64) {
        if sink.rate != ANALYSIS_RATE {
            samples = Resampler::new(ANALYSIS_RATE, sink.rate).process(&samples);
        }
        let audio = RealtimeCommand::UserAudio(f32_to_i16(&samples));
        if sink.commands.send(audio).await.is_err() {
            return;
        }
        let turn = Event::AudioTurn {
            track_id: self.track.track_id.clone(),
            start_us,
            end_us,
        };
        let _ = self.inbox.send(turn).await;
    }

    /// Hands the utterance to the agent's transcriber without blocking detection.
    fn transcribe(&self, state: &TrackState, start_us: u64, end_us: u64) {
        let samples = f32_to_i16(&self.utterance(state, start_us, end_us));
        let utterance = Utterance {
            track_id: self.track.track_id.clone(),
            sample_rate: ANALYSIS_RATE,
            samples,
            start_us,
            end_us,
        };
        let fut = self.hooks.transcribe(utterance, self.handle.clone());
        let inbox = self.inbox.clone();
        let cancel = self.cancel.clone();
        let track_id = self.track.track_id.clone();
        tokio::spawn(async move {
            let result = tokio::select! {
                _ = cancel.cancelled() => return,
                r = fut => r,
            };
            match result {
                Ok(Some(text)) => {
                    let event = Event::Utterance {
                        track_id,
                        text,
                        start_us,
                        end_us,
                    };
                    let _ = inbox.send(event).await;
                }
                Ok(None) => {}
                Err(e) => tracing::warn!(track_id, error = %e, "transcription failed"),
            }
        });
    }
}

/// Longest run of lost frames filled in; a longer gap is reported but not filled.
const MAX_CONCEALED_FRAMES: u64 = 25;

/// Turns a track's binary frames into PCM.
enum TrackDecoder {
    /// Raw PCM; remembers the last frame's length to fill gaps with silence.
    Pcm {
        format: AudioFormat,
        last_frames: usize,
    },
    Opus(OpusDecoder),
}

impl TrackDecoder {
    fn new(track: &AudioTrack, format: AudioFormat) -> Result<Self, String> {
        match track.codec {
            AudioCodec::PcmS16le => Ok(Self::Pcm {
                format,
                last_frames: format.sample_rate as usize / 50,
            }),
            AudioCodec::Opus => OpusDecoder::new(format)
                .map(Self::Opus)
                .map_err(|e| e.to_string()),
        }
    }

    fn decode(&mut self, bytes: &[u8]) -> Result<AudioFrame, String> {
        match self {
            Self::Pcm {
                format,
                last_frames,
            } => {
                let frame = AudioFrame::decode_s16le(*format, bytes).map_err(|e| e.to_string())?;
                *last_frames = frame.frames();
                Ok(frame)
            }
            Self::Opus(d) => d.decode(bytes).map_err(|e| e.to_string()),
        }
    }

    /// Stands in for one lost frame.
    fn conceal(&mut self) -> Result<AudioFrame, String> {
        match self {
            Self::Pcm {
                format,
                last_frames,
            } => {
                let n = *last_frames * usize::from(format.channels);
                AudioFrame::new(*format, vec![0i16; n]).map_err(|e| e.to_string())
            }
            Self::Opus(d) => d.conceal().map_err(|e| e.to_string()),
        }
    }
}

fn us_to_samples(us: u64) -> u64 {
    us * u64::from(ANALYSIS_RATE) / 1_000_000
}

struct TrackState {
    decoder: TrackDecoder,
    jitter: JitterBuffer<Vec<u8>>,
    resampler: Resampler,
    framer: VadFramer<Box<dyn Vad>>,
    detector: TurnDetector,
    buffer: SampleBuffer,
    echo: Option<TrackEcho>,
    preroll: usize,
    /// Samples kept while no turn is open: pre-roll plus the longest unconfirmed onset.
    idle_keep: usize,
    max_buffer: usize,
}

/// A track's echo canceller and its place on the session clock.
struct TrackEcho {
    canceller: EchoCanceller,
    /// Session sample index of the track's first analysis sample, set by the first audio.
    anchor: Option<u64>,
    /// Analysis samples given to the canceller so far.
    position: u64,
}

impl TrackState {
    fn new(track: &AudioTrack, opts: &AudioOptions, speaks: bool) -> Result<Self, String> {
        let preroll = (ANALYSIS_RATE as usize * opts.preroll_ms as usize) / 1000;
        let max_turn = opts.turn.max_turn_us.unwrap_or(60_000_000);
        let format = AudioFormat {
            sample_rate: track.sample_rate,
            channels: track.channels,
        };
        Ok(Self {
            decoder: TrackDecoder::new(track, format)?,
            jitter: JitterBuffer::new(1, opts.jitter_window.max(1)),
            resampler: Resampler::new(track.sample_rate, ANALYSIS_RATE),
            framer: VadFramer::new(opts.vad.detector()),
            detector: TurnDetector::new(opts.turn.clone()),
            buffer: SampleBuffer::default(),
            echo: opts.echo.clone().filter(|_| speaks).map(|cfg| TrackEcho {
                canceller: EchoCanceller::new(cfg),
                anchor: None,
                position: 0,
            }),
            preroll,
            idle_keep: preroll + us_to_samples(opts.turn.min_speech_us) as usize,
            max_buffer: preroll + us_to_samples(max_turn) as usize + ANALYSIS_RATE as usize,
        })
    }
}

/// Recent analysis-rate samples, addressed by their index in the track's stream.
#[derive(Default)]
struct SampleBuffer {
    samples: VecDeque<f32>,
    /// Stream index of `samples[0]`.
    start: u64,
}

impl SampleBuffer {
    fn extend(&mut self, more: &[f32]) {
        self.samples.extend(more);
    }

    fn keep_last(&mut self, n: usize) {
        let excess = self.samples.len().saturating_sub(n);
        self.samples.drain(..excess);
        self.start += excess as u64;
    }

    /// Samples with stream index in `[from, to)`, clipped to what is still held.
    fn range(&self, from: u64, to: u64) -> Vec<f32> {
        let end = self.start + self.samples.len() as u64;
        let (from, to) = (from.max(self.start), to.min(end));
        if from >= to {
            return Vec::new();
        }
        let a = (from - self.start) as usize;
        let b = (to - self.start) as usize;
        self.samples.range(a..b).copied().collect()
    }
}
