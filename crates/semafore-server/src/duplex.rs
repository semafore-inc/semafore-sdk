//! Realtime duplex replies: a [`RealtimeModel`] hears utterances and speaks the reply itself.
//!
//! Turn taking stays with the runtime: its speech detection decides when an utterance ends,
//! echo cancellation and barge-in decide when a reply is interrupted. The model replaces the
//! transcriber, chat model and speech model of a turn.
//!
//! A reply's audio is cut into chunks of about [`DuplexOptions::chunk_ms`] on frame boundaries,
//! so chunk ends never add padding mid-sentence. Each chunk opens with an `output.delta` that
//! carries the transcript received since the previous chunk (providers stream the transcript
//! ahead of the audio, so this text is approximate), and its audio follows under the same
//! `chunk_seq` as with a speech model. The heard prefix reported by `playback.ack` (or, without
//! it, the time since the first frame was sent) becomes a `Truncate` in audio milliseconds, so
//! the model's own record of the reply ends where the user stopped hearing it.

use crate::speech::{OutputEncoder, OutputPlan};
use semafore_core::reducer::Event;
use semafore_models::{
    ModelError, RealtimeCommand, RealtimeEvent, RealtimeModel, RealtimeSetup, ToolCall,
};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

/// Tunables for realtime replies.
#[derive(Clone, Debug)]
pub struct DuplexOptions {
    /// Audio per output chunk (and per `playback.ack` unit).
    pub chunk_ms: u32,
    /// Commands queued for the model connection.
    pub queue: usize,
}

impl Default for DuplexOptions {
    fn default() -> Self {
        Self {
            chunk_ms: 1000,
            queue: 256,
        }
    }
}

/// Opens the model connection in the background. Commands sent before it is open wait in the
/// queue; a failed connection arrives as [`RealtimeEvent::Closed`].
pub(crate) fn open(
    model: Arc<dyn RealtimeModel>,
    setup: RealtimeSetup,
    queue: usize,
    cancel: CancellationToken,
) -> (mpsc::Sender<RealtimeCommand>, mpsc::Receiver<RealtimeEvent>) {
    let (cmd_tx, mut cmd_rx) = mpsc::channel::<RealtimeCommand>(queue.max(1));
    let (ev_tx, ev_rx) = mpsc::channel(256);
    tokio::spawn(async move {
        let connected = tokio::select! {
            _ = cancel.cancelled() => return,
            c = model.connect(setup, cancel.clone()) => c,
        };
        let mut conn = match connected {
            Ok(c) => c,
            Err(e) => {
                let reason = connect_failure(&e);
                let _ = ev_tx.send(RealtimeEvent::Closed { reason }).await;
                return;
            }
        };
        loop {
            tokio::select! {
                _ = cancel.cancelled() => return,
                c = cmd_rx.recv() => match c {
                    Some(c) => {
                        if conn.commands.send(c).await.is_err() {
                            // The provider ends with `Closed`, read below.
                        }
                    }
                    None => return,
                },
                e = conn.events.recv() => match e {
                    Some(e) => {
                        let closed = matches!(e, RealtimeEvent::Closed { .. });
                        if ev_tx.send(e).await.is_err() || closed {
                            return;
                        }
                    }
                    None => {
                        let reason = "realtime model connection ended".to_owned();
                        let _ = ev_tx.send(RealtimeEvent::Closed { reason }).await;
                        return;
                    }
                },
            }
        }
    });
    (cmd_tx, ev_rx)
}

/// A client-safe reason; provider details go to the log.
fn connect_failure(e: &ModelError) -> String {
    tracing::warn!(error = %e, "realtime model connection failed");
    let s = e.to_string();
    s.chars().take(200).collect()
}

/// The chunk currently receiving audio.
struct OpenChunk {
    seq: u64,
    frames: u64,
    /// The newest frame, held back so the frame marked last is really the chunk's last.
    held: Option<Vec<u8>>,
}

/// One reply in progress (and, after it ends, while it may still be playing).
pub(crate) struct DuplexOutput {
    pub output_id: String,
    pub generation: u64,
    /// Transcript received but not yet sent.
    text: String,
    encoder: Option<OutputEncoder>,
    frame_ms: u32,
    frames_per_chunk: u64,
    chunk: Option<OpenChunk>,
    /// `output.delta` chunks sent; equals the reducer's `chunk_seq`.
    sent_chunks: u64,
    /// Frames per sent chunk, indexed by `chunk_seq - 1`.
    chunk_frames: Vec<u64>,
    pub calls: Vec<ToolCall>,
    pub rounds: usize,
    first_audio: Option<Instant>,
    pub cancelled: bool,
}

impl DuplexOutput {
    /// `plan` is the spoken output plan; without one the reply is text only.
    pub fn new(
        output_id: String,
        generation: u64,
        plan: Option<&OutputPlan>,
        chunk_ms: u32,
    ) -> Self {
        let encoder = plan.and_then(|p| match p.encoder() {
            Ok(e) => Some(e),
            Err(e) => {
                tracing::warn!(error = %e, "realtime output encoder failed; reply is text only");
                None
            }
        });
        let frame_ms = plan.map_or(1, |p| p.frame_ms.max(1));
        Self {
            output_id,
            generation,
            text: String::new(),
            encoder,
            frame_ms,
            frames_per_chunk: u64::from(chunk_ms.max(frame_ms) / frame_ms),
            chunk: None,
            sent_chunks: 0,
            chunk_frames: Vec::new(),
            calls: Vec::new(),
            rounds: 0,
            first_audio: None,
            cancelled: false,
        }
    }

    fn speaks(&self) -> bool {
        self.encoder.is_some()
    }

    pub fn text(&mut self, text: String, out: &mut Vec<Event>) {
        if self.speaks() {
            self.text.push_str(&text);
        } else if !text.is_empty() {
            self.send_text(text, out);
        }
    }

    pub fn audio(&mut self, samples: &[i16], now: Instant, out: &mut Vec<Event>) {
        let Some(encoder) = self.encoder.as_mut() else {
            return;
        };
        let frames = encoder.push(samples);
        for frame in frames {
            self.first_audio.get_or_insert(now);
            self.frame(frame, out);
        }
    }

    fn frame(&mut self, frame: Vec<u8>, out: &mut Vec<Event>) {
        if self.chunk.is_none() {
            let text = std::mem::take(&mut self.text);
            self.send_text(text, out);
            self.chunk = Some(OpenChunk {
                seq: self.sent_chunks,
                frames: 0,
                held: None,
            });
        }
        let Some(chunk) = self.chunk.as_mut() else {
            return;
        };
        chunk.frames += 1;
        if let Some(ready) = chunk.held.replace(frame) {
            out.push(self.audio_event(self.chunk_seq(), false, ready));
        }
        if self
            .chunk
            .as_ref()
            .is_some_and(|c| c.frames >= self.frames_per_chunk)
        {
            self.close_chunk(out);
        }
    }

    fn chunk_seq(&self) -> u64 {
        self.chunk.as_ref().map_or(self.sent_chunks, |c| c.seq)
    }

    fn close_chunk(&mut self, out: &mut Vec<Event>) {
        if let Some(chunk) = self.chunk.take() {
            self.chunk_frames.push(chunk.frames);
            out.push(self.audio_event(chunk.seq, true, chunk.held.unwrap_or_default()));
        }
    }

    fn send_text(&mut self, text: String, out: &mut Vec<Event>) {
        self.sent_chunks += 1;
        out.push(Event::OutputChunk {
            output_id: self.output_id.clone(),
            generation: self.generation,
            text,
        });
    }

    fn audio_event(&self, chunk_seq: u64, last: bool, payload: Vec<u8>) -> Event {
        Event::OutputAudio {
            output_id: self.output_id.clone(),
            generation: self.generation,
            chunk_seq,
            last,
            payload,
        }
    }

    /// A model round ended. With `last`, the reply ends: the encoder's partial frame and any
    /// transcript past the audio go out, and every chunk ends with its last frame.
    pub fn round_done(&mut self, last: bool, out: &mut Vec<Event>) {
        if last && let Some(tail) = self.encoder.as_mut().and_then(OutputEncoder::finish) {
            self.frame(tail, out);
        }
        self.close_chunk(out);
        if last && !self.text.is_empty() {
            let text = std::mem::take(&mut self.text);
            self.send_text(text, out);
            if self.speaks() {
                self.chunk_frames.push(0);
                out.push(self.audio_event(self.sent_chunks, true, Vec::new()));
            }
        }
    }

    /// Milliseconds of reply audio the user heard: the first `played` chunks when playout is
    /// known, otherwise the time since the first frame went out, at most what was sent.
    pub fn heard_ms(&self, played: Option<u64>, now: Instant) -> Option<u64> {
        if !self.speaks() {
            return None;
        }
        let sent_frames: u64 =
            self.chunk_frames.iter().sum::<u64>() + self.chunk.as_ref().map_or(0, |c| c.frames);
        let frame_ms = u64::from(self.frame_ms);
        let ms = match played {
            Some(n) => {
                let n = usize::try_from(n)
                    .unwrap_or(usize::MAX)
                    .min(self.chunk_frames.len());
                self.chunk_frames[..n].iter().sum::<u64>() * frame_ms
            }
            None => match self.first_audio {
                Some(t) => {
                    let elapsed =
                        u64::try_from(now.duration_since(t).as_millis()).unwrap_or(u64::MAX);
                    elapsed.min(sent_frames * frame_ms)
                }
                None => 0,
            },
        };
        Some(ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::SpeechOptions;
    use semafore_core::protocol::{AudioCodec, AudioOutputFormat};

    fn plan() -> OutputPlan {
        let format = AudioOutputFormat {
            binary_id: 1,
            codec: AudioCodec::PcmS16le,
            sample_rate: 24_000,
            channels: 1,
        };
        OutputPlan::new(&SpeechOptions::default(), 24_000, &format, 16 * 1024)
    }

    /// (chunk_seq, last, bytes) of audio events and the texts of chunk events, in order.
    fn summary(events: &[Event]) -> Vec<String> {
        events
            .iter()
            .map(|e| match e {
                Event::OutputChunk { text, .. } => format!("text:{text}"),
                Event::OutputAudio {
                    chunk_seq,
                    last,
                    payload,
                    ..
                } => {
                    format!(
                        "audio:{chunk_seq}:{}:{}",
                        if *last { "last" } else { "-" },
                        payload.len()
                    )
                }
                other => format!("{other:?}"),
            })
            .collect()
    }

    #[test]
    fn audio_is_cut_into_chunks_on_frame_boundaries_each_opened_by_its_text() {
        // 40 ms frames (960 samples, 1920 bytes) and 120 ms chunks: three frames per chunk.
        let mut o = DuplexOutput::new("out_1".into(), 1, Some(&plan()), 120);
        let mut out = Vec::new();
        let now = Instant::now();
        o.text("Hello ".into(), &mut out);
        assert!(out.is_empty(), "text waits for its audio");
        o.audio(&[1; 960 * 4 + 100], now, &mut out);
        o.text("there.".into(), &mut out);
        o.round_done(true, &mut out);
        assert_eq!(
            summary(&out),
            vec![
                "text:Hello ",
                "audio:1:-:1920",
                "audio:1:-:1920",
                "audio:1:last:1920",
                // The fourth frame opens chunk 2 before "there." arrives.
                "text:",
                "audio:2:-:1920",
                "audio:2:last:200",
                "text:there.",
                "audio:3:last:0",
            ]
        );
        assert_eq!(o.heard_ms(Some(1), now), Some(120));
        assert_eq!(o.heard_ms(Some(9), now), Some(200));
    }

    #[test]
    fn transcript_past_the_audio_ends_in_its_own_silent_chunk() {
        let mut o = DuplexOutput::new("out_1".into(), 1, Some(&plan()), 1000);
        let mut out = Vec::new();
        o.text("a".into(), &mut out);
        o.audio(&[1; 960], Instant::now(), &mut out);
        o.text("b".into(), &mut out);
        o.round_done(true, &mut out);
        assert_eq!(
            summary(&out),
            vec!["text:a", "audio:1:last:1920", "text:b", "audio:2:last:0"]
        );
    }

    #[test]
    fn a_tool_round_closes_the_chunk_without_flushing_the_encoder() {
        let mut o = DuplexOutput::new("out_1".into(), 1, Some(&plan()), 1000);
        let mut out = Vec::new();
        o.audio(&[1; 960 + 480], Instant::now(), &mut out);
        o.round_done(false, &mut out);
        o.audio(&[1; 480], Instant::now(), &mut out);
        o.round_done(true, &mut out);
        assert_eq!(
            summary(&out),
            vec!["text:", "audio:1:last:1920", "text:", "audio:2:last:1920"]
        );
    }

    #[test]
    fn text_only_replies_stream_text_as_it_comes() {
        let mut o = DuplexOutput::new("out_1".into(), 1, None, 1000);
        let mut out = Vec::new();
        o.text("a".into(), &mut out);
        o.audio(&[1; 960], Instant::now(), &mut out);
        o.text("b".into(), &mut out);
        o.round_done(true, &mut out);
        assert_eq!(summary(&out), vec!["text:a", "text:b"]);
        assert_eq!(o.heard_ms(None, Instant::now()), None);
    }

    #[tokio::test(start_paused = true)]
    async fn without_playback_acks_heard_time_is_elapsed_time_capped_by_audio_sent() {
        let mut o = DuplexOutput::new("out_1".into(), 1, Some(&plan()), 1000);
        let mut out = Vec::new();
        o.audio(&[1; 960 * 5], Instant::now(), &mut out);
        tokio::time::advance(std::time::Duration::from_millis(150)).await;
        assert_eq!(o.heard_ms(None, Instant::now()), Some(150));
        tokio::time::advance(std::time::Duration::from_secs(5)).await;
        assert_eq!(o.heard_ms(None, Instant::now()), Some(200));
    }
}
