//! Echo of the agent's own voice must not interrupt it; the user speaking over it still must.
//!
//! A simulated client plays the spoken reply in real time, acknowledges each chunk as it
//! finishes, and feeds what it played back into its microphone 160 ms later through a room echo
//! path, as a laptop speaker and microphone would. The tokio clock is paused, so time advances
//! only through the client's 20 ms ticks and the run is deterministic.

use semafore_core::protocol::binary;
use semafore_core::protocol::*;
use semafore_core::reducer::{Event, SessionConfig};
use semafore_media::opus::OpusDecoder;
use semafore_media::pcm::AudioFormat;
use semafore_models::{FakeModel, FakeSpeech, FakeStep};
use semafore_server::*;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

const RATE: usize = 16_000;
const TICK: usize = RATE / 50; // 20 ms
const ECHO_DELAY: usize = RATE * 160 / 1000;

fn client(body: ClientMessage) -> Event {
    Event::Client {
        frame: ClientFrame {
            v: PROTOCOL_VERSION.into(),
            session_id: "sess_echo".into(),
            attachment_epoch: 1,
            command_window: None,
            command_id: None,
            body,
        },
    }
}

/// About six seconds of speech.
fn long_reply() -> FakeModel {
    let sentence = "This is a fairly long sentence that the agent says out loud to the user. ";
    let steps = (0..8)
        .map(|_| FakeStep::Text {
            text: sentence.into(),
            delay_ms: 10,
        })
        .collect();
    FakeModel::new(vec![steps])
}

#[derive(Debug, Default)]
struct Call {
    /// (ms since start, frame)
    frames: Vec<(u64, ServerFrame)>,
    played_samples: usize,
}

impl Call {
    fn barge_ins(&self) -> Vec<u64> {
        self.frames
            .iter()
            .filter(|(_, f)| {
                matches!(&f.body, ServerMessage::OutputInvalidated(i)
                    if i.reason == InvalidationReason::BargeIn)
            })
            .map(|(t, _)| *t)
            .collect()
    }
}

/// Runs one call. `user` is when the user talks over the agent (start, end) in ms.
async fn call(echo: bool, user: Option<(u64, u64)>, seconds: u64) -> Call {
    call_with(echo, user, seconds, AudioCodec::PcmS16le).await
}

/// [`call`] with spoken output in `codec`.
async fn call_with(echo: bool, user: Option<(u64, u64)>, seconds: u64, codec: AudioCodec) -> Call {
    let mut config = SessionConfig::new("sess_echo");
    config.features = vec![
        "text.control".into(),
        FEATURE_AUDIO_INPUT.into(),
        FEATURE_AUDIO_OUTPUT.into(),
        FEATURE_PLAYBACK_ACK.into(),
        FEATURE_AUDIO_OPUS.into(),
    ];
    config.audio_output = Some(AudioOutputFormat {
        binary_id: 1,
        codec,
        sample_rate: RATE as u32,
        channels: 1,
    });
    let mut decoder = OpusDecoder::new(AudioFormat {
        sample_rate: RATE as u32,
        channels: 1,
    })
    .unwrap();
    let mut opts = SessionOptions::new(config);
    if !echo {
        opts.audio.echo = None;
    }
    let speech = Arc::new(FakeSpeech::default());
    let mut session = start_session_with_speech(
        opts,
        Arc::new(long_reply()),
        Some(speech),
        Arc::new(NoHooks),
    );
    let open = TrackOpen {
        track_id: "mic".into(),
        binary_id: 7,
        codec: AudioCodec::PcmS16le.into(),
        sample_rate: RATE as u32,
        channels: 1,
    };
    session
        .events
        .send(client(ClientMessage::TrackOpen(open)))
        .await
        .unwrap();
    let ask = ObservationSubmit {
        track_id: "user".into(),
        track_seq: 1,
        captured_at: 1,
        data: ObservationData::Text {
            text: "talk to me".into(),
        },
    };
    session
        .events
        .send(client(ClientMessage::ObservationSubmit(ask)))
        .await
        .unwrap();

    let mut out = Call::default();
    // Playout queue, and where each chunk's audio ends in it: (end, output_id, generation, chunk).
    let mut queue: VecDeque<i16> = VecDeque::new();
    let mut ends: VecDeque<(usize, u64, u64)> = VecDeque::new();
    let mut queued_total = 0usize;
    let mut output_id = String::new();
    let mut room: VecDeque<f32> = vec![0.0; ECHO_DELAY + 90].into();
    for tick in 0..(seconds * 50) {
        let now_ms = tick * 20;
        while let Ok(f) = session.frames.try_recv() {
            match &f.body {
                ServerMessage::OutputDelta(d) => output_id.clone_from(&d.output_id),
                ServerMessage::OutputInvalidated(_) => {
                    // Stop playing what the runtime invalidated.
                    queued_total -= queue.len();
                    queue.clear();
                    ends.clear();
                }
                _ => {}
            }
            out.frames.push((now_ms, f));
        }
        while let Ok(bytes) = session.media_out.try_recv() {
            let f = binary::decode_output(&bytes).unwrap();
            let pcm: Vec<i16> = match codec {
                AudioCodec::PcmS16le => f
                    .payload
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| i16::from_le_bytes([b[0], b[1]]))
                    .collect(),
                AudioCodec::Opus if f.payload.is_empty() => Vec::new(),
                AudioCodec::Opus => decoder.decode(f.payload).unwrap().samples().to_vec(),
            };
            let before = queue.len();
            queue.extend(pcm);
            queued_total += queue.len() - before;
            if f.last_in_chunk {
                ends.push_back((queued_total, f.generation, f.chunk_seq));
            }
        }
        // Play 20 ms and acknowledge finished chunks.
        let mut played = Vec::with_capacity(TICK);
        for _ in 0..TICK {
            played.push(queue.pop_front().map_or(0.0, |s| f32::from(s) / 32768.0));
        }
        out.played_samples += TICK;
        let consumed = queued_total - queue.len();
        while let Some(&(end, generation, chunk)) = ends.front() {
            if end > consumed {
                break;
            }
            ends.pop_front();
            let ack = PlaybackAck {
                output_id: output_id.clone(),
                generation,
                chunk_start_seq: chunk,
                chunk_end_seq: chunk,
            };
            session
                .events
                .send(client(ClientMessage::PlaybackAck(ack)))
                .await
                .unwrap();
        }
        // The room: what was played comes back 160 ms later through a short echo path.
        room.extend(&played);
        let mut mic = Vec::with_capacity(TICK * 2);
        for i in 0..TICK {
            let echo = 0.6 * room[i + 90] + 0.2 * room[i + 50] - 0.1 * room[i];
            let t = (tick as usize * TICK + i) as f32 / RATE as f32;
            let user_voice = match user {
                Some((a, b)) if (a..b).contains(&now_ms) => {
                    0.3 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
                }
                _ => 0.0,
            };
            let s = ((echo + user_voice) * 32767.0).clamp(-32768.0, 32767.0) as i16;
            mic.extend_from_slice(&s.to_le_bytes());
        }
        room.drain(..TICK);
        let _ = session.media.try_send(MediaPacket {
            binary_id: 7,
            seq: tick as u32 + 1,
            payload: mic,
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    session.close();
    out
}

#[tokio::test(start_paused = true)]
async fn without_echo_cancellation_the_agent_interrupts_itself() {
    let c = call(false, None, 4).await;
    assert!(
        !c.barge_ins().is_empty(),
        "expected the echo to barge in without cancellation"
    );
}

#[tokio::test(start_paused = true)]
async fn echo_of_the_reply_does_not_interrupt_it() {
    let c = call(true, None, 9).await;
    assert_eq!(c.barge_ins(), Vec::<u64>::new());
    let completed = c
        .frames
        .iter()
        .any(|(_, f)| matches!(f.body, ServerMessage::OutputCompleted(_)));
    assert!(completed);
    let speech: Vec<_> = c
        .frames
        .iter()
        .filter(|(_, f)| matches!(f.body, ServerMessage::InputSpeech(_)))
        .collect();
    assert!(speech.is_empty(), "echo detected as speech: {speech:?}");
}

#[tokio::test(start_paused = true)]
async fn the_user_still_barges_in_over_the_echo() {
    let c = call(true, Some((3_000, 4_000)), 5).await;
    let barge = c.barge_ins();
    assert_eq!(barge.len(), 1, "{barge:?}");
    // Barge-in needs 250 ms of speech; allow onset, framing and one tick.
    assert!(
        (3_200..3_600).contains(&barge[0]),
        "barge-in at {} ms",
        barge[0]
    );
}

#[tokio::test(start_paused = true)]
async fn echo_of_an_opus_reply_is_cancelled_too() {
    let quiet = call_with(true, None, 9, AudioCodec::Opus).await;
    assert_eq!(quiet.barge_ins(), Vec::<u64>::new());
    assert!(
        !quiet
            .frames
            .iter()
            .any(|(_, f)| matches!(f.body, ServerMessage::InputSpeech(_)))
    );
    let user = call_with(true, Some((3_000, 4_000)), 5, AudioCodec::Opus).await;
    let barge = user.barge_ins();
    assert_eq!(barge.len(), 1, "{barge:?}");
    assert!(
        (3_200..3_600).contains(&barge[0]),
        "barge-in at {}",
        barge[0]
    );
}
