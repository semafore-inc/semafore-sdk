//! Input audio end to end: binary frames → jitter → resample → VAD → turn detection →
//! transcriber → user turn, and barge-in over live output.

use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::binary;
use semafore_core::protocol::*;
use semafore_core::reducer::{Event, SessionConfig};
use semafore_models::{BoxFuture, FakeModel};
use semafore_server::*;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_tungstenite::tungstenite;

const RATE: u32 = 48_000;
const PACKET_MS: u32 = 20;

/// One 20 ms stereo `s16le` packet: a 220 Hz tone, or digital silence.
fn packet(tone: bool, index: u32) -> Vec<u8> {
    let frames = RATE * PACKET_MS / 1000;
    let mut out = Vec::with_capacity(frames as usize * 4);
    for i in 0..frames {
        let t = (index * frames + i) as f32 / RATE as f32;
        let v = if tone {
            (0.4 * (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 32767.0) as i16
        } else {
            0
        };
        out.extend_from_slice(&v.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Silence, tone, silence, as (tone?, packet index) in sending order.
fn speech_script(lead_ms: u32, speech_ms: u32, tail_ms: u32) -> Vec<bool> {
    let n = |ms: u32| (ms / PACKET_MS) as usize;
    let mut v = vec![false; n(lead_ms)];
    v.extend(vec![true; n(speech_ms)]);
    v.extend(vec![false; n(tail_ms)]);
    v
}

/// Returns fixed text and records each utterance's length in samples.
struct Transcriber {
    text: &'static str,
    lengths: Mutex<Vec<(usize, u64, u64)>>,
}

impl AgentHooks for Transcriber {
    fn transcribe(
        &self,
        utterance: Utterance,
        _session: SessionHandle,
    ) -> BoxFuture<Result<Option<String>, String>> {
        assert_eq!(utterance.sample_rate, 16_000);
        self.lengths.lock().unwrap().push((
            utterance.samples.len(),
            utterance.start_us,
            utterance.end_us,
        ));
        let text = self.text.to_owned();
        Box::pin(async move { Ok(Some(text)) })
    }
}

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn recv(ws: &mut Ws) -> Value {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("timed out")
            .unwrap()
            .unwrap();
        if let tungstenite::Message::Text(t) = msg {
            return serde_json::from_str(t.as_str()).unwrap();
        }
    }
}

async fn send_json(ws: &mut Ws, v: Value) {
    ws.send(tungstenite::Message::Text(v.to_string().into()))
        .await
        .unwrap();
}

async fn send_bin(ws: &mut Ws, bytes: Vec<u8>) {
    ws.send(tungstenite::Message::Binary(bytes.into()))
        .await
        .unwrap();
}

fn frame(session: &Value, kind: &str, payload: Value, command: Option<&str>) -> Value {
    let mut f = json!({"v": "1.0", "type": kind, "session_id": session["session_id"],
        "attachment_epoch": session["attachment_epoch"], "payload": payload});
    if let Some(id) = command {
        f["command_window"] = session["payload"]["command_window"]["id"].clone();
        f["command_id"] = json!(id);
    }
    f
}

#[tokio::test]
async fn spoken_turn_over_websocket_becomes_a_reply() {
    let hooks = Arc::new(Transcriber {
        text: "hello from audio",
        lengths: Mutex::new(Vec::new()),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let runtime = Arc::new(Runtime::new(Arc::new(FakeModel::echo(1)), hooks.clone()));
    tokio::spawn(serve(
        listener,
        runtime,
        tokio_util::sync::CancellationToken::new(),
    ));
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/agent"))
        .await
        .unwrap();
    send_json(
        &mut ws,
        json!({"v": "1.0", "type": "runtime.hello", "payload": {"versions": ["1.0"],
            "required": ["text.control", "audio.input"], "optional": []}}),
    )
    .await;
    let welcome = recv(&mut ws).await;
    assert_eq!(welcome["type"], "runtime.welcome");
    assert!(
        welcome["payload"]["features"]
            .as_array()
            .unwrap()
            .contains(&json!("audio.input"))
    );

    let open = json!({"track_id": "mic", "binary_id": 7, "codec": "pcm_s16le",
        "sample_rate": RATE, "channels": 2});
    send_json(&mut ws, frame(&welcome, "track.open", open, Some("cmd_1"))).await;
    let ack = recv(&mut ws).await;
    assert_eq!(ack["payload"]["result"]["status"], "opened");

    // Malformed and unknown-track binary frames are refused without ending the session.
    send_bin(&mut ws, vec![9, 0, 0, 7, 0, 0, 0, 1]).await;
    assert_eq!(recv(&mut ws).await["payload"]["code"], "invalid_track");
    send_bin(&mut ws, binary::encode(99, 1, &packet(false, 0))).await;
    assert_eq!(recv(&mut ws).await["payload"]["code"], "invalid_track");

    // 0.4 s silence, 0.8 s speech, 1 s silence. Packets 30 and 31 arrive swapped and 45 is
    // lost, so the jitter window reorders one pair and reports one gap.
    let script = speech_script(400, 800, 1_000);
    let mut order: Vec<u32> = (1..=script.len() as u32).collect();
    order.swap(29, 30);
    order.retain(|&s| s != 45);
    for seq in order {
        let tone = script[(seq - 1) as usize];
        send_bin(&mut ws, binary::encode(7, seq, &packet(tone, seq - 1))).await;
    }

    let mut seen = Vec::new();
    let mut reply = String::new();
    loop {
        let f = recv(&mut ws).await;
        let kind = f["type"].as_str().unwrap().to_owned();
        match kind.as_str() {
            "output.delta" => reply.push_str(f["payload"]["text"].as_str().unwrap()),
            "output.completed" => break,
            "runtime.error" => panic!("unexpected error {f}"),
            _ => {}
        }
        seen.push(f);
    }
    assert_eq!(reply, "hello from audio");

    let gap = seen
        .iter()
        .find(|f| f["type"] == "observation.gap")
        .unwrap();
    assert_eq!(gap["payload"]["track_id"], "mic");
    assert_eq!(
        (
            gap["payload"]["from_seq"].clone(),
            gap["payload"]["to_seq"].clone()
        ),
        (json!(45), json!(45))
    );

    let speech: Vec<&Value> = seen
        .iter()
        .filter(|f| f["type"] == "input.speech")
        .collect();
    assert_eq!(speech.len(), 2, "{speech:?}");
    assert_eq!(speech[0]["payload"]["state"], "started");
    assert_eq!(speech[1]["payload"]["state"], "ended");
    // The lost 20 ms packet is filled with silence, so the track keeps time after it.
    let start = speech[0]["payload"]["start_us"].as_u64().unwrap();
    let end = speech[1]["payload"]["end_us"].as_u64().unwrap();
    assert!((380_000..=440_000).contains(&start), "start {start}");
    assert!((1_180_000..=1_240_000).contains(&end), "end {end}");

    let lengths = hooks.lengths.lock().unwrap().clone();
    assert_eq!(lengths.len(), 1);
    let (samples, u_start, u_end) = lengths[0];
    assert_eq!((u_start, u_end), (start, end));
    // Speech plus 300 ms pre-roll at 16 kHz.
    let expected = ((end - start) + 300_000) * 16 / 1000;
    assert!(
        (samples as i64 - expected as i64).abs() <= 640,
        "samples {samples}, expected about {expected}"
    );
}

fn client(body: ClientMessage, command: Option<&str>) -> Event {
    Event::Client {
        frame: ClientFrame {
            v: PROTOCOL_VERSION.into(),
            session_id: "sess_a".into(),
            attachment_epoch: 1,
            command_window: command.map(|_| "cw_1".into()),
            command_id: command.map(str::to_owned),
            body,
        },
    }
}

async fn until(session: &mut Session, kind: &str) -> Vec<ServerFrame> {
    let mut out = Vec::new();
    loop {
        let f = tokio::time::timeout(Duration::from_secs(10), session.frames.recv())
            .await
            .expect("timed out")
            .expect("session ended");
        let done = f.body.type_name() == kind;
        out.push(f);
        if done {
            return out;
        }
    }
}

#[tokio::test]
async fn speaking_over_live_output_barges_in() {
    let mut config = SessionConfig::new("sess_a");
    config.features.push(FEATURE_AUDIO_INPUT.into());
    let hooks = Arc::new(Transcriber {
        text: "stop",
        lengths: Mutex::new(Vec::new()),
    });
    let mut s = start_session(
        SessionOptions::new(config),
        Arc::new(FakeModel::echo(200)),
        hooks,
    );
    s.frames.recv().await.unwrap();
    let open = TrackOpen {
        track_id: "mic".into(),
        binary_id: 1,
        codec: AudioCodec::PcmS16le.into(),
        sample_rate: RATE,
        channels: 2,
    };
    s.events
        .send(client(ClientMessage::TrackOpen(open), Some("cmd_1")))
        .await
        .unwrap();
    until(&mut s, "command.ack").await;

    let text = ObservationData::Text {
        text: "one two three four five six seven eight nine ten".into(),
    };
    let obs = ObservationSubmit {
        track_id: "user".into(),
        track_seq: 1,
        captured_at: 0,
        data: text,
    };
    s.events
        .send(client(ClientMessage::ObservationSubmit(obs), None))
        .await
        .unwrap();
    until(&mut s, "output.delta").await;

    // 0.5 s of speech while the reply streams: barge-in fires at 250 ms of speech.
    for (i, tone) in speech_script(0, 500, 0).into_iter().enumerate() {
        let seq = i as u32 + 1;
        s.media
            .try_send(MediaPacket {
                binary_id: 1,
                seq,
                payload: packet(tone, seq - 1),
            })
            .unwrap();
    }
    let frames = until(&mut s, "output.invalidated").await;
    let ServerMessage::OutputInvalidated(inv) = &frames.last().unwrap().body else {
        unreachable!()
    };
    assert_eq!(inv.reason, InvalidationReason::BargeIn);
    assert_eq!(inv.generation, 1);
    assert!(
        frames.iter().any(|f| matches!(&f.body,
            ServerMessage::InputSpeech(sp) if sp.state == SpeechState::Started)),
        "speech start precedes the barge-in"
    );
}
