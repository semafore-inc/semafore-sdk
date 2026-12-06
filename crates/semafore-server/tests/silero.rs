//! Silero VAD on input tracks: real (synthesized) speech opens and closes a turn; a steady tone,
//! which the energy detector takes for speech, does not. Needs `make sdk-models`.
#![cfg(feature = "silero")]

use semafore_core::protocol::*;
use semafore_core::reducer::{Event, SessionConfig};
use semafore_media::silero::SileroModel;
use semafore_models::{BoxFuture, FakeModel};
use semafore_server::*;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn assets() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/models")
}

fn model() -> Option<SileroModel> {
    let path = assets().join("silero_vad_16k_op15.onnx");
    if !path.exists() {
        eprintln!("skipped: no Silero model (make sdk-models)");
        return None;
    }
    Some(SileroModel::load(path).unwrap())
}

/// The synthesized utterance as 16 kHz mono samples.
fn speech() -> Option<Vec<i16>> {
    let wav = std::fs::read(assets().join("speech.wav")).ok()?;
    let data = wav.windows(4).position(|w| w == b"data")? + 8;
    Some(
        wav[data..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect(),
    )
}

#[derive(Default)]
struct Transcriber {
    spans: Mutex<Vec<(u64, u64)>>,
}

impl AgentHooks for Transcriber {
    fn transcribe(
        &self,
        utterance: Utterance,
        _session: SessionHandle,
    ) -> BoxFuture<Result<Option<String>, String>> {
        self.spans
            .lock()
            .unwrap()
            .push((utterance.start_us, utterance.end_us));
        Box::pin(async { Ok(Some("a table for two".to_owned())) })
    }
}

fn client(body: ClientMessage) -> Event {
    Event::Client {
        frame: ClientFrame {
            v: PROTOCOL_VERSION.into(),
            session_id: "sess_silero".into(),
            attachment_epoch: 1,
            command_window: None,
            command_id: None,
            body,
        },
    }
}

/// Streams `samples` (16 kHz mono) in 20 ms packets, then collects frames for `settle`.
async fn listen(
    model: SileroModel,
    hooks: Arc<Transcriber>,
    samples: &[i16],
    settle: Duration,
) -> Vec<ServerFrame> {
    let mut config = SessionConfig::new("sess_silero");
    config.features.push(FEATURE_AUDIO_INPUT.into());
    let mut opts = SessionOptions::new(config);
    opts.audio = opts.audio.with_silero(model);
    let mut s = start_session(opts, Arc::new(FakeModel::echo(1)), hooks);
    let open = TrackOpen {
        track_id: "mic".into(),
        binary_id: 3,
        codec: AudioCodec::PcmS16le.into(),
        sample_rate: 16_000,
        channels: 1,
    };
    s.events
        .send(client(ClientMessage::TrackOpen(open)))
        .await
        .unwrap();
    for (i, packet) in samples.chunks(320).enumerate() {
        let payload = packet.iter().flat_map(|v| v.to_le_bytes()).collect();
        s.media
            .send(MediaPacket {
                binary_id: 3,
                seq: i as u32 + 1,
                payload,
            })
            .await
            .unwrap();
    }
    let mut frames = Vec::new();
    let deadline = tokio::time::Instant::now() + settle;
    while let Ok(Some(f)) = tokio::time::timeout_at(deadline, s.frames.recv()).await {
        let done = matches!(f.body, ServerMessage::OutputCompleted(_));
        frames.push(f);
        if done {
            break;
        }
    }
    frames
}

fn speech_events(frames: &[ServerFrame]) -> Vec<&InputSpeech> {
    frames
        .iter()
        .filter_map(|f| match &f.body {
            ServerMessage::InputSpeech(s) => Some(s),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn speech_opens_and_closes_one_turn() {
    let (Some(model), Some(speech)) = (model(), speech()) else {
        eprintln!("skipped: needs the Silero model and the speech sample (make sdk-models)");
        return;
    };
    let mut audio = vec![0i16; 16_000];
    audio.extend(&speech);
    audio.extend(vec![0i16; 16_000]);
    let hooks = Arc::new(Transcriber::default());
    let frames = listen(model, hooks.clone(), &audio, Duration::from_secs(10)).await;
    let reply: String = frames
        .iter()
        .filter_map(|f| match &f.body {
            ServerMessage::OutputDelta(d) => Some(d.text.as_str()),
            _ => None,
        })
        .collect();
    assert!(reply.starts_with("a table for two"), "{reply}");
    // The sample is two sentences; the voice pauses longer than the 600 ms end of turn between
    // them, so there are one or two turns, never one per word.
    let spans = hooks.spans.lock().unwrap().clone();
    assert!((1..=2).contains(&spans.len()), "{spans:?}");
    let (start, end) = (spans[0].0, spans[spans.len() - 1].1);
    // Where the voice really starts and stops in the sample (it has its own lead-in).
    let audible = |v: &&i16| v.unsigned_abs() > 300;
    let us = |samples: usize| 1_000_000 + samples as u64 * 1_000_000 / 16_000;
    let onset = us(speech.iter().position(|v| audible(&v)).unwrap());
    let offset = us(speech.iter().rposition(|v| audible(&v)).unwrap());
    assert!(
        start + 64_000 >= onset && start <= onset + 200_000,
        "start {start}, voice from {onset}"
    );
    assert!(
        end + 400_000 >= offset && end <= offset + 200_000,
        "end {end}, voice until {offset}"
    );
    let states: Vec<_> = speech_events(&frames).iter().map(|s| s.state).collect();
    let turn = [SpeechState::Started, SpeechState::Ended];
    assert_eq!(states, turn.repeat(spans.len()));
}

#[tokio::test]
async fn a_steady_tone_is_not_a_turn() {
    let Some(model) = model() else { return };
    let tone: Vec<i16> = (0..32_000)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            (0.4 * (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 32767.0) as i16
        })
        .collect();
    let hooks = Arc::new(Transcriber::default());
    let frames = listen(model, hooks.clone(), &tone, Duration::from_millis(500)).await;
    assert!(speech_events(&frames).is_empty(), "{frames:?}");
    assert!(hooks.spans.lock().unwrap().is_empty());
}
