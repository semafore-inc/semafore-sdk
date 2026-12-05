//! Realtime duplex replies end to end over a real WebSocket: the runtime detects the utterance,
//! the realtime model hears it and speaks the reply, interrupts cancel and truncate it, tool
//! calls round-trip, and a model that cannot connect fails turns cleanly.

use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::binary;
use semafore_models::{
    BoxFuture, FakeModel, FakeRealtime, FakeReply, ModelError, RealtimeCapabilities,
    RealtimeCommand, RealtimeConnection, RealtimeFormat, RealtimeModel, RealtimeSetup, ToolCall,
    ToolSpec,
};
use semafore_server::*;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;
use tokio_util::sync::CancellationToken;

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

const RATE: u32 = 16_000;
const PACKET_MS: u32 = 20;

#[derive(Debug)]
enum Got {
    Json(Value),
    Audio {
        generation: u64,
        chunk_seq: u64,
        last: bool,
        samples: usize,
    },
}

async fn next(ws: &mut Ws, wait: Duration) -> Option<Got> {
    loop {
        let msg = tokio::time::timeout(wait, ws.next()).await.ok()??.ok()?;
        match msg {
            Message::Text(t) => return Some(Got::Json(serde_json::from_str(t.as_str()).unwrap())),
            Message::Binary(b) => {
                let f = binary::decode_output(&b).expect("output audio frame");
                return Some(Got::Audio {
                    generation: f.generation,
                    chunk_seq: f.chunk_seq,
                    last: f.last_in_chunk,
                    samples: f.payload.len() / 2,
                });
            }
            _ => {}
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

fn say(welcome: &Value, seq: u64, text: &str) -> Value {
    frame(
        welcome,
        "observation.submit",
        json!({"track_id": "user", "track_seq": seq, "captured_at": seq,
            "data": {"kind": "text", "text": text}}),
        None,
    )
}

/// One 20 ms mono packet at 16 kHz: a 220 Hz tone or silence.
fn packet(tone: bool, index: u32) -> Vec<u8> {
    let n = RATE * PACKET_MS / 1000;
    (0..n)
        .flat_map(|i| {
            let t = (index * n + i) as f32 / RATE as f32;
            let v = if tone {
                (0.4 * (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 32767.0) as i16
            } else {
                0
            };
            v.to_le_bytes()
        })
        .collect()
}

async fn start(runtime: Runtime) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, Arc::new(runtime), CancellationToken::new()));
    format!("ws://{addr}/agent")
}

async fn connect(url: &str, required: &[&str], optional: &[&str]) -> (Ws, Value) {
    let (mut ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    send_json(
        &mut ws,
        json!({"v": "1.0", "type": "runtime.hello", "payload": {"versions": ["1.0"],
            "required": required, "optional": optional}}),
    )
    .await;
    let Some(Got::Json(welcome)) = next(&mut ws, Duration::from_secs(5)).await else {
        panic!("no welcome")
    };
    assert_eq!(welcome["type"], "runtime.welcome", "{welcome}");
    (ws, welcome)
}

/// Hooks whose transcriber must never run: a realtime model hears utterances itself.
struct NoTranscriber;

impl AgentHooks for NoTranscriber {
    fn transcribe(
        &self,
        _: Utterance,
        _: SessionHandle,
    ) -> BoxFuture<Result<Option<String>, String>> {
        panic!("the transcriber ran although a realtime model answers turns")
    }
}

fn runtime(fake: &FakeRealtime, hooks: Arc<dyn AgentHooks>) -> Runtime {
    Runtime::new(Arc::new(FakeModel::echo(1)), hooks).with_realtime(Arc::new(fake.clone()))
}

#[tokio::test]
async fn a_spoken_turn_is_heard_and_answered_by_the_realtime_model() {
    let fake = FakeRealtime::new(vec![FakeReply::Say {
        text: "Sure thing then".into(),
        ms_per_word: 300,
    }]);
    let url = start(runtime(&fake, Arc::new(NoTranscriber))).await;
    let (mut ws, welcome) =
        connect(&url, &["text.control", "audio.input", "audio.output"], &[]).await;
    assert_eq!(welcome["payload"]["audio_output"]["sample_rate"], 24_000);
    let open = json!({"track_id": "mic", "binary_id": 7, "codec": "pcm_s16le",
        "sample_rate": RATE, "channels": 1});
    send_json(&mut ws, frame(&welcome, "track.open", open, Some("c1"))).await;
    // 0.4 s silence, 0.8 s speech, 1 s silence.
    let script: Vec<bool> = (0..110).map(|i| (20..60).contains(&i)).collect();
    for (i, tone) in script.iter().enumerate() {
        let seq = i as u32 + 1;
        let bytes = binary::encode(7, seq, &packet(*tone, i as u32));
        ws.send(Message::Binary(bytes.into())).await.unwrap();
    }

    let mut text = String::new();
    let mut audio = 0usize;
    let mut lasts = Vec::new();
    let mut speech = Vec::new();
    let mut completed = None;
    while let Some(got) = next(&mut ws, Duration::from_secs(5)).await {
        match got {
            Got::Json(v) => match v["type"].as_str().unwrap() {
                "output.delta" => text.push_str(v["payload"]["text"].as_str().unwrap()),
                "input.speech" => speech.push(v["payload"]["state"].clone()),
                "output.completed" => completed = Some(v),
                "runtime.error" => panic!("unexpected {v}"),
                _ => {}
            },
            Got::Audio {
                generation,
                chunk_seq,
                last,
                samples,
            } => {
                assert_eq!(generation, 1);
                audio += samples;
                if last {
                    lasts.push(chunk_seq);
                }
            }
        }
        // Audio frames and control frames are not mutually ordered: stop once every chunk
        // the completion names has ended.
        if let Some(c) = &completed
            && Some(lasts.len() as u64) == c["payload"]["last_chunk_seq"].as_u64()
        {
            break;
        }
    }
    assert_eq!(speech, [json!("started"), json!("ended")]);
    assert_eq!(text, "Sure thing then");
    // Three words of 300 ms at 24 kHz: under one second, so one audio chunk. The fake streams
    // each word's transcript just before its audio, so words after the first arrive while
    // chunk 1 is open and end the reply in a silent chunk 2; every chunk ends exactly once.
    assert_eq!(audio, 21_600);
    assert_eq!(lasts, [1, 2]);
    let completed = completed.unwrap();
    assert_eq!(completed["payload"]["last_chunk_seq"], 2);

    // The utterance went to the model as 24 kHz audio before the reply was requested.
    let commands = fake.commands();
    let heard = commands
        .iter()
        .position(|c| matches!(c, RealtimeCommand::UserAudio(_)))
        .expect("user audio");
    let RealtimeCommand::UserAudio(samples) = &commands[heard] else {
        unreachable!()
    };
    let ms = samples.len() * 1000 / 24_000;
    assert!((800..=1_400).contains(&ms), "utterance {ms} ms");
    let respond = commands
        .iter()
        .position(|c| *c == RealtimeCommand::Respond { tag: 1 })
        .expect("respond");
    assert!(heard < respond, "{commands:?}");
    assert!(fake.setups()[0].audio_output);
}

#[tokio::test]
async fn an_interrupt_cancels_the_reply_and_truncates_it_to_what_was_played() {
    let commands = interrupt_after_one_chunk(true).await;
    // Chunk 1 is 25 frames of 40 ms.
    assert!(
        commands.contains(&RealtimeCommand::Truncate {
            tag: 1,
            played_ms: 1000
        }),
        "{commands:?}"
    );
}

#[tokio::test]
async fn a_model_that_cannot_truncate_is_only_cancelled() {
    let commands = interrupt_after_one_chunk(false).await;
    assert!(
        !commands
            .iter()
            .any(|c| matches!(c, RealtimeCommand::Truncate { .. })),
        "{commands:?}"
    );
}

/// Plays a long reply, acks chunk 1, interrupts, and returns the commands the model received.
async fn interrupt_after_one_chunk(truncate: bool) -> Vec<RealtimeCommand> {
    let mut fake = FakeRealtime::new(vec![FakeReply::Say {
        text: "one two three four five six seven eight nine ten".into(),
        ms_per_word: 400,
    }]);
    fake.caps.truncate = truncate;
    let url = start(runtime(&fake, Arc::new(NoHooks))).await;
    let (mut ws, welcome) =
        connect(&url, &["text.control", "audio.output", "playback.ack"], &[]).await;
    send_json(&mut ws, say(&welcome, 1, "count")).await;
    // Wait for chunk 1 to end, acknowledge it as played, then interrupt.
    while !matches!(
        next(&mut ws, Duration::from_secs(5)).await.expect("audio"),
        Got::Audio {
            chunk_seq: 1,
            last: true,
            ..
        }
    ) {}
    let ack =
        json!({"output_id": "out_1", "generation": 1, "chunk_start_seq": 1, "chunk_end_seq": 1});
    send_json(&mut ws, frame(&welcome, "playback.ack", ack, Some("a1"))).await;
    let interrupt = frame(
        &welcome,
        "interaction.interrupt",
        json!({"generation": 1}),
        Some("i1"),
    );
    send_json(&mut ws, interrupt).await;
    let mut invalidated = None;
    while let Some(got) = next(&mut ws, Duration::from_millis(500)).await {
        if let Got::Json(v) = got
            && v["type"] == "output.invalidated"
        {
            invalidated = Some(v);
        }
    }
    let inv = invalidated.expect("output.invalidated");
    assert_eq!(inv["payload"]["last_played_chunk_seq"], 1);
    let commands = fake.commands();
    assert!(
        commands.contains(&RealtimeCommand::UserText("count".into())),
        "{commands:?}"
    );
    assert!(
        commands.contains(&RealtimeCommand::Cancel { tag: 1 }),
        "{commands:?}"
    );
    commands
}

struct Lookup;

impl AgentHooks for Lookup {
    fn tools(&self) -> Vec<ToolSpec> {
        vec![ToolSpec {
            name: "lookup".into(),
            description: "find an object".into(),
            parameters: json!({"type": "object"}),
        }]
    }

    fn call_tool(&self, call: ToolCall, _: SessionHandle) -> BoxFuture<Result<Value, String>> {
        Box::pin(async move { Ok(json!(format!("found {}", call.arguments))) })
    }
}

#[tokio::test]
async fn tool_calls_round_trip_and_text_only_clients_get_text() {
    let call = ToolCall {
        id: "call_1".into(),
        name: "lookup".into(),
        arguments: "{\"q\":\"keys\"}".into(),
    };
    let fake = FakeRealtime::new(vec![
        FakeReply::Call(call),
        FakeReply::Say {
            text: "On the table.".into(),
            ms_per_word: 100,
        },
    ]);
    let url = start(runtime(&fake, Arc::new(Lookup))).await;
    let (mut ws, welcome) = connect(&url, &["text.control"], &[]).await;
    assert!(
        welcome["payload"]
            .get("audio_output")
            .is_none_or(Value::is_null)
    );
    send_json(&mut ws, say(&welcome, 1, "where are my keys")).await;
    let mut text = String::new();
    loop {
        match next(&mut ws, Duration::from_secs(5)).await.expect("reply") {
            Got::Json(v) if v["type"] == "output.delta" => {
                text.push_str(v["payload"]["text"].as_str().unwrap());
            }
            Got::Json(v) if v["type"] == "output.completed" => break,
            Got::Json(v) if v["type"] == "runtime.error" => panic!("{v}"),
            Got::Audio { .. } => panic!("audio for a text-only client"),
            _ => {}
        }
    }
    assert_eq!(text, "On the table.");
    let commands = fake.commands();
    let result = RealtimeCommand::ToolResult {
        call_id: "call_1".into(),
        output: "found {\"q\":\"keys\"}".into(),
    };
    let at = commands
        .iter()
        .position(|c| *c == result)
        .expect("tool result");
    assert_eq!(commands[at + 1], RealtimeCommand::Respond { tag: 1 });
    let setup = &fake.setups()[0];
    assert!(!setup.audio_output);
    assert_eq!(setup.tools[0].name, "lookup");
}

/// A realtime model whose connection always fails.
struct Unreachable;

impl RealtimeModel for Unreachable {
    fn name(&self) -> &str {
        "unreachable"
    }

    fn format(&self) -> RealtimeFormat {
        RealtimeFormat {
            input_rate: 24_000,
            output_rate: 24_000,
        }
    }

    fn capabilities(&self) -> RealtimeCapabilities {
        RealtimeCapabilities {
            tool_calls: false,
            truncate: false,
            input_transcript: false,
            video_input: false,
        }
    }

    fn connect(
        &self,
        _: RealtimeSetup,
        _: CancellationToken,
    ) -> BoxFuture<Result<RealtimeConnection, ModelError>> {
        Box::pin(async { Err(ModelError::Request("handshake returned HTTP 401".into())) })
    }
}

#[tokio::test]
async fn a_model_that_cannot_connect_fails_each_turn_cleanly() {
    let rt = Runtime::new(Arc::new(FakeModel::echo(1)), Arc::new(NoHooks))
        .with_realtime(Arc::new(Unreachable));
    let url = start(rt).await;
    let (mut ws, welcome) = connect(&url, &["text.control"], &[]).await;
    for (seq, turn) in [(1, "hello"), (2, "again")] {
        send_json(&mut ws, say(&welcome, seq, turn)).await;
        loop {
            match next(&mut ws, Duration::from_secs(5))
                .await
                .expect("failure")
            {
                Got::Json(v) if v["type"] == "runtime.error" => {
                    assert_eq!(v["payload"]["code"], "model_failed", "{v}");
                    let message = v["payload"]["message"].as_str().unwrap();
                    assert!(message.contains("realtime model unavailable"), "{message}");
                    assert!(message.contains("HTTP 401"), "{message}");
                    break;
                }
                Got::Json(v) if v["type"] == "output.completed" => panic!("{v}"),
                _ => {}
            }
        }
    }
}

/// A JPEG-signed camera still in a kind-3 frame.
fn still(seq: u32, captured_at_ms: u64) -> Vec<u8> {
    let payload = [0xFF, 0xD8, 0xFF, 0xE0, seq as u8, 0xFF, 0xD9];
    binary::encode_image(&binary::ImageFrame {
        binary_id: 7,
        seq,
        captured_at_ms,
        payload: &payload,
    })
}

async fn images_seen(fake: &FakeRealtime, video_input: bool) -> Vec<Vec<u8>> {
    let mut fake = fake.clone();
    fake.caps.video_input = video_input;
    let url = start(runtime(&fake, Arc::new(NoHooks))).await;
    let (mut ws, welcome) = connect(&url, &["text.control", "video.input"], &[]).await;
    let open = json!({"track_id": "camera", "binary_id": 7, "codec": "jpeg"});
    send_json(&mut ws, frame(&welcome, "track.open", open, Some("c1"))).await;
    next(&mut ws, Duration::from_secs(5))
        .await
        .expect("track.open result");
    // The budget runs on arrival time: a still right after the first is dropped, one sent
    // 800 ms later (past the 750 ms slack of a 1/s budget) is accepted.
    for (seq, at, wait_ms) in [(1, 0, 0), (2, 10, 0), (3, 810, 800)] {
        tokio::time::sleep(Duration::from_millis(wait_ms)).await;
        ws.send(Message::Binary(still(seq, at).into()))
            .await
            .unwrap();
    }
    send_json(&mut ws, say(&welcome, 1, "what do you see")).await;
    loop {
        match next(&mut ws, Duration::from_secs(5)).await {
            Some(Got::Json(f)) if f["type"] == "output.completed" => break,
            Some(_) => {}
            None => panic!("no reply"),
        }
    }
    fake.commands()
        .into_iter()
        .filter_map(|c| match c {
            RealtimeCommand::Image(i) => Some(i.data.to_vec()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn accepted_camera_stills_stream_to_a_realtime_model_that_sees_video() {
    let fake = FakeRealtime::new(vec![]);
    let seen = images_seen(&fake, true).await;
    assert_eq!(seen.len(), 2, "only stills the sampler accepted");
    assert_eq!((seen[0][4], seen[1][4]), (1, 3));

    let blind = FakeRealtime::new(vec![]);
    assert!(images_seen(&blind, false).await.is_empty());
}
