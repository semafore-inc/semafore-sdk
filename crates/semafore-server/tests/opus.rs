//! Opus over a real WebSocket: Opus microphone tracks (with a lost packet concealed) and spoken
//! replies encoded as Opus packets, negotiated with `audio.opus`.

use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::binary;
use semafore_media::opus::{OpusDecoder, OpusEncoder};
use semafore_media::pcm::AudioFormat;
use semafore_models::{BoxFuture, FakeModel, FakeSpeech, FakeStep};
use semafore_server::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

const MIC: AudioFormat = AudioFormat {
    sample_rate: 48_000,
    channels: 2,
};

/// Records each utterance's span.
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
        Box::pin(async { Ok(Some("heard you".to_owned())) })
    }
}

enum Got {
    Json(Value),
    Audio(Vec<u8>),
}

async fn next(ws: &mut Ws) -> Got {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("timed out")
            .unwrap()
            .unwrap();
        match msg {
            Message::Text(t) => return Got::Json(serde_json::from_str(t.as_str()).unwrap()),
            Message::Binary(b) => return Got::Audio(b.to_vec()),
            _ => {}
        }
    }
}

async fn next_json(ws: &mut Ws) -> Value {
    loop {
        if let Got::Json(v) = next(ws).await {
            return v;
        }
    }
}

async fn send_json(ws: &mut Ws, v: Value) {
    ws.send(Message::Text(v.to_string().into())).await.unwrap();
}

fn frame(welcome: &Value, kind: &str, payload: Value, command: Option<&str>) -> Value {
    let mut f = json!({"v": "1.0", "type": kind, "session_id": welcome["session_id"],
        "attachment_epoch": welcome["attachment_epoch"], "payload": payload});
    if let Some(id) = command {
        f["command_window"] = welcome["payload"]["command_window"]["id"].clone();
        f["command_id"] = json!(id);
    }
    f
}

async fn connect(runtime: Runtime, optional: &[&str]) -> (Ws, Value) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(
        listener,
        Arc::new(runtime),
        tokio_util::sync::CancellationToken::new(),
    ));
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/agent"))
        .await
        .unwrap();
    send_json(
        &mut ws,
        json!({"v": "1.0", "type": "runtime.hello", "payload": {"versions": ["1.0"],
            "required": ["text.control"], "optional": optional}}),
    )
    .await;
    let welcome = next_json(&mut ws).await;
    assert_eq!(welcome["type"], "runtime.welcome", "{welcome}");
    (ws, welcome)
}

async fn open_track(ws: &mut Ws, welcome: &Value, rate: u32, channels: u16) -> Value {
    let open = json!({"track_id": "mic", "binary_id": 7, "codec": "opus",
        "sample_rate": rate, "channels": channels});
    let command = format!("cmd_open_{rate}_{channels}");
    send_json(ws, frame(welcome, "track.open", open, Some(&command))).await;
    loop {
        let f = next_json(ws).await;
        if f["type"] == "command.ack" {
            return f["payload"]["result"].clone();
        }
    }
}

/// Stereo 20 ms of a 220 Hz tone, or silence, for packet `index`.
fn pcm(tone: bool, index: usize) -> Vec<i16> {
    let frames = MIC.sample_rate as usize / 50;
    (0..frames)
        .flat_map(|i| {
            let t = (index * frames + i) as f32 / MIC.sample_rate as f32;
            let v = if tone {
                (0.4 * (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 32767.0) as i16
            } else {
                0
            };
            [v, v]
        })
        .collect()
}

#[tokio::test]
async fn opus_microphone_is_heard_and_a_lost_packet_keeps_time() {
    let hooks = Arc::new(Transcriber::default());
    let runtime = Runtime::new(Arc::new(FakeModel::echo(1)), hooks.clone());
    let (mut ws, welcome) = connect(runtime, &["audio.input", "audio.opus"]).await;
    assert_eq!(
        open_track(&mut ws, &welcome, 48_000, 2).await["status"],
        "opened"
    );

    // 0.4 s silence, 0.8 s tone, 1 s silence in 20 ms Opus packets. Packets 43 to 47 (100 ms
    // of the tone) are lost and concealed, so the track keeps time.
    let script: Vec<bool> = (0..110).map(|i| (20..60).contains(&i)).collect();
    let mut enc = OpusEncoder::new(MIC, 20).unwrap();
    for (i, &tone) in script.iter().enumerate() {
        let packets = enc.push(&pcm(tone, i)).unwrap();
        assert_eq!(packets.len(), 1);
        let seq = i as u32 + 1;
        if (43..=47).contains(&seq) {
            continue;
        }
        let bytes = binary::encode(7, seq, &packets[0]);
        ws.send(Message::Binary(bytes.into())).await.unwrap();
    }

    let mut seen = Vec::new();
    loop {
        let f = next_json(&mut ws).await;
        match f["type"].as_str().unwrap() {
            "output.completed" => break,
            "runtime.error" => panic!("unexpected error {f}"),
            _ => seen.push(f),
        }
    }
    // The jitter window passes each lost packet on its own.
    let lost: Vec<u64> = seen
        .iter()
        .filter(|f| f["type"] == "observation.gap")
        .flat_map(|g| {
            let from = g["payload"]["from_seq"].as_u64().unwrap();
            from..=g["payload"]["to_seq"].as_u64().unwrap()
        })
        .collect();
    assert_eq!(lost, vec![43, 44, 45, 46, 47]);
    let spans = hooks.spans.lock().unwrap().clone();
    assert_eq!(spans.len(), 1, "{spans:?}");
    let (start, end) = spans[0];
    // Opus adds a few milliseconds of delay; without concealment the end would be 100 ms early.
    assert!((380_000..=440_000).contains(&start), "start {start}");
    assert!((1_180_000..=1_240_000).contains(&end), "end {end}");
}

#[tokio::test]
async fn opus_tracks_need_the_feature_and_an_opus_rate() {
    let hooks = Arc::new(Transcriber::default());
    let runtime = Runtime::new(Arc::new(FakeModel::echo(1)), hooks.clone());
    let (mut ws, welcome) = connect(runtime, &["audio.input"]).await;
    assert_eq!(
        open_track(&mut ws, &welcome, 48_000, 1).await["status"],
        "rejected"
    );

    let runtime = Runtime::new(Arc::new(FakeModel::echo(1)), hooks);
    let (mut ws, welcome) = connect(runtime, &["audio.input", "audio.opus"]).await;
    assert_eq!(
        open_track(&mut ws, &welcome, 44_100, 1).await["status"],
        "rejected"
    );
    assert_eq!(
        open_track(&mut ws, &welcome, 16_000, 1).await["status"],
        "opened"
    );
}

#[tokio::test]
async fn replies_are_spoken_as_opus_packets() {
    // The second chunk's audio (12 characters, 120 ms) fills exactly three 40 ms packets.
    let sentences = ["Hello there. ", "It is fine. "];
    let steps = sentences
        .iter()
        .map(|s| FakeStep::Text {
            text: (*s).into(),
            delay_ms: 5,
        })
        .collect();
    let speech = FakeSpeech::default();
    let runtime = Runtime::new(Arc::new(FakeModel::new(vec![steps])), Arc::new(NoHooks))
        .with_speech(Arc::new(speech.clone()));
    let (mut ws, welcome) = connect(runtime, &["audio.output", "audio.opus"]).await;
    let format = &welcome["payload"]["audio_output"];
    assert_eq!(format["codec"], "opus");
    assert_eq!(format["sample_rate"], 16_000);

    let say = json!({"track_id": "user", "track_seq": 1, "captured_at": 1,
        "data": {"kind": "text", "text": "hi"}});
    send_json(&mut ws, frame(&welcome, "observation.submit", say, None)).await;

    let mut chunks: BTreeMap<u64, String> = BTreeMap::new();
    // Per chunk: decoded samples, frames, frames marked last.
    let mut audio: BTreeMap<u64, (usize, usize, usize)> = BTreeMap::new();
    let mut decoder = OpusDecoder::new(AudioFormat {
        sample_rate: 16_000,
        channels: 1,
    })
    .unwrap();
    let mut completed = false;
    while !completed || audio.values().map(|a| a.2).sum::<usize>() < chunks.len() {
        match next(&mut ws).await {
            Got::Json(f) => match f["type"].as_str().unwrap() {
                "output.delta" => {
                    let seq = f["payload"]["chunk_seq"].as_u64().unwrap();
                    chunks.insert(seq, f["payload"]["text"].as_str().unwrap().into());
                }
                "output.completed" => completed = true,
                "runtime.error" => panic!("unexpected error {f}"),
                _ => {}
            },
            Got::Audio(bytes) => {
                let f = binary::decode_output(&bytes).unwrap();
                let entry = audio.entry(f.chunk_seq).or_default();
                assert_eq!(entry.2, 0, "frame after the last of chunk {}", f.chunk_seq);
                // A chunk with audio never ends on an empty frame.
                assert!(
                    !f.payload.is_empty(),
                    "empty frame in chunk {}",
                    f.chunk_seq
                );
                entry.0 += decoder.decode(f.payload).unwrap().frames();
                entry.1 += 1;
                entry.2 += usize::from(f.last_in_chunk);
            }
        }
    }
    assert_eq!(chunks.len(), 2);
    for (seq, text) in &chunks {
        let (samples, frames, lasts) = audio[seq];
        // 40 ms packets at 16 kHz; the tail is padded to a whole packet.
        let expected = speech.samples_for(text).div_ceil(640) * 640;
        assert_eq!(
            (samples, frames, lasts),
            (expected, expected / 640, 1),
            "chunk {seq}"
        );
    }
}
