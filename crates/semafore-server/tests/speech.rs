//! Spoken output end to end: model text → segments → speech model → output audio frames over a
//! real WebSocket, tied to `output.delta` chunks and the playback ledger.

use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::binary;
use semafore_models::{
    BoxFuture, FakeModel, FakeSpeech, FakeStep, ModelError, SpeechFormat, SpeechModel,
    SpeechRequest,
};
use semafore_server::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;
use tokio_util::sync::CancellationToken;

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// A received frame: JSON control or a decoded output audio frame.
#[derive(Debug)]
enum Got {
    Json(Value),
    Audio {
        seq: u32,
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
                assert_eq!(f.binary_id, OUTPUT_AUDIO_BINARY_ID);
                assert_eq!(f.payload.len() % 2, 0);
                return Some(Got::Audio {
                    seq: f.seq,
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

async fn start(runtime: Runtime) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(
        listener,
        Arc::new(runtime),
        tokio_util::sync::CancellationToken::new(),
    ));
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
    (ws, welcome)
}

/// Counts the samples a speech model produced, whether or not they reached the client.
struct Counting {
    inner: FakeSpeech,
    produced: Arc<AtomicUsize>,
}

impl SpeechModel for Counting {
    fn name(&self) -> &str {
        "counting"
    }

    fn format(&self) -> SpeechFormat {
        self.inner.format()
    }

    fn synthesize(
        &self,
        request: SpeechRequest,
        audio: mpsc::Sender<Vec<i16>>,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<(), ModelError>> {
        let (tx, mut rx) = mpsc::channel::<Vec<i16>>(1);
        let inner = self.inner.synthesize(request, tx, cancel);
        let produced = self.produced.clone();
        Box::pin(async move {
            let run = tokio::spawn(inner);
            while let Some(piece) = rx.recv().await {
                produced.fetch_add(piece.len(), Ordering::SeqCst);
                if audio.send(piece).await.is_err() {
                    break;
                }
            }
            run.await.unwrap_or(Ok(()))
        })
    }
}

fn text_steps(pieces: &[&str]) -> Vec<FakeStep> {
    pieces
        .iter()
        .map(|t| FakeStep::Text {
            text: (*t).to_owned(),
            delay_ms: 5,
        })
        .collect()
}

#[tokio::test]
async fn replies_are_spoken_chunk_by_chunk_and_acknowledged() {
    let speech = FakeSpeech {
        piece: 333,
        ..FakeSpeech::default()
    };
    let model = FakeModel::new(vec![text_steps(&[
        "Hel",
        "lo there.",
        " How are",
        " you? By",
        "e",
    ])]);
    let runtime =
        Runtime::new(Arc::new(model), Arc::new(NoHooks)).with_speech(Arc::new(speech.clone()));
    let url = start(runtime).await;
    let (mut ws, welcome) =
        connect(&url, &["text.control"], &["audio.output", "playback.ack"]).await;
    let features = welcome["payload"]["features"].as_array().unwrap();
    assert!(features.contains(&json!("audio.output")), "{welcome}");
    assert_eq!(
        welcome["payload"]["audio_output"],
        json!({"binary_id": 1, "codec": "pcm_s16le", "sample_rate": 16000, "channels": 1})
    );

    send_json(&mut ws, say(&welcome, 1, "hi")).await;
    let mut deltas: Vec<(u64, String)> = Vec::new();
    let mut completed = None;
    let mut audio: BTreeMap<u64, Vec<(u32, bool, usize)>> = BTreeMap::new();
    let mut last_seq = 0;
    let mut last_chunk = 0;
    // Until the text completed and every chunk's last audio frame arrived.
    while completed.is_none()
        || deltas
            .iter()
            .any(|(c, _)| !audio.get(c).is_some_and(|f| f.iter().any(|x| x.1)))
    {
        match next(&mut ws, Duration::from_secs(5))
            .await
            .expect("timed out")
        {
            Got::Json(v) => match v["type"].as_str().unwrap() {
                "output.delta" => deltas.push((
                    v["payload"]["chunk_seq"].as_u64().unwrap(),
                    v["payload"]["text"].as_str().unwrap().to_owned(),
                )),
                "output.completed" => completed = Some(v),
                other => panic!("unexpected {other}: {v}"),
            },
            Got::Audio {
                seq,
                generation,
                chunk_seq,
                last,
                samples,
            } => {
                assert_eq!(seq, last_seq + 1, "audio frames are numbered without gaps");
                last_seq = seq;
                assert_eq!(generation, 1);
                assert!(chunk_seq >= last_chunk, "chunks are spoken in order");
                last_chunk = chunk_seq;
                assert!(samples <= 640, "40 ms frames at 16 kHz");
                let frames = audio.entry(chunk_seq).or_default();
                assert!(
                    !frames.iter().any(|f| f.1),
                    "no frame after a chunk's last frame"
                );
                frames.push((seq, last, samples));
            }
        }
    }
    let texts: Vec<&str> = deltas.iter().map(|(_, t)| t.as_str()).collect();
    assert_eq!(texts, ["Hello there. ", "How are you? ", "Bye"]);
    assert_eq!(completed.unwrap()["payload"]["last_chunk_seq"], 3);
    for (chunk, text) in &deltas {
        let total: usize = audio[chunk].iter().map(|f| f.2).sum();
        assert_eq!(
            total,
            speech.samples_for(text),
            "chunk {chunk} audio length"
        );
    }

    // The client acknowledges what it played, counting the same chunks.
    let ack =
        json!({"output_id": "out_1", "generation": 1, "chunk_start_seq": 1, "chunk_end_seq": 3});
    send_json(&mut ws, frame(&welcome, "playback.ack", ack, Some("a1"))).await;
    let Some(Got::Json(v)) = next(&mut ws, Duration::from_secs(5)).await else {
        panic!("no ack")
    };
    assert_eq!(
        v["payload"]["result"],
        json!({"status": "applied", "played_through": 3})
    );
}

#[tokio::test]
async fn interrupt_stops_speech_of_the_closed_generation() {
    let speech = FakeSpeech {
        piece: 160,
        delay: Duration::from_millis(20),
        ..FakeSpeech::default()
    };
    let long = "This sentence is long enough to take several seconds to speak aloud. ";
    // The second sentence comes late, so only chunk 1 has been sent when the user interrupts.
    let mut steps = text_steps(&[long]);
    steps.push(FakeStep::Text {
        text: "And another one follows it here.".into(),
        delay_ms: 3_000,
    });
    let model = FakeModel::new(vec![steps]);
    let produced = Arc::new(AtomicUsize::new(0));
    let counting = Counting {
        inner: speech.clone(),
        produced: produced.clone(),
    };
    let runtime = Runtime::new(Arc::new(model), Arc::new(NoHooks)).with_speech(Arc::new(counting));
    let url = start(runtime).await;
    let (mut ws, welcome) = connect(&url, &["text.control", "audio.output"], &[]).await;
    send_json(&mut ws, say(&welcome, 1, "talk")).await;

    // Wait for the first audio, then interrupt.
    loop {
        if let Some(Got::Audio { .. }) = next(&mut ws, Duration::from_secs(5)).await {
            break;
        }
    }
    let interrupt = frame(
        &welcome,
        "interaction.interrupt",
        json!({"generation": 1}),
        Some("i1"),
    );
    send_json(&mut ws, interrupt).await;
    let mut invalidated = None;
    let mut after = 0usize;
    let mut spoken = 0usize;
    // Collect until the line has been quiet for 300 ms.
    while let Some(got) = next(&mut ws, Duration::from_millis(300)).await {
        match got {
            Got::Json(v) if v["type"] == "output.invalidated" => invalidated = Some(v),
            Got::Json(_) => {}
            Got::Audio { samples, .. } => {
                spoken += samples;
                if invalidated.is_some() {
                    after += 1;
                }
            }
        }
    }
    let inv = invalidated.expect("output.invalidated");
    assert_eq!(inv["payload"]["reason"], "user_interrupt");
    assert_eq!(inv["payload"]["last_sent_chunk_seq"], 1);
    // Frames already queued may still arrive; synthesis itself stopped.
    assert!(after <= 2, "{after} audio frames after the invalidation");
    assert!(
        spoken < speech.samples_for(long) / 2,
        "spoke {spoken} samples"
    );
    // Synthesis itself stopped, not only delivery: well after the whole sentence would have
    // been synthesized (about 1.4 s at this pace), well under it was produced.
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    let made = produced.load(Ordering::SeqCst);
    assert!(
        made < speech.samples_for(long) / 2,
        "synthesized {made} samples"
    );
}

#[tokio::test]
async fn without_the_feature_text_is_unsegmented_and_silent() {
    let model = FakeModel::new(vec![text_steps(&["Hel", "lo."])]);
    let runtime = Runtime::new(Arc::new(model), Arc::new(NoHooks))
        .with_speech(Arc::new(FakeSpeech::default()));
    let url = start(runtime).await;
    let (mut ws, welcome) = connect(&url, &["text.control"], &[]).await;
    assert!(welcome["payload"].get("audio_output").is_none());
    send_json(&mut ws, say(&welcome, 1, "hi")).await;
    let mut texts = Vec::new();
    while let Some(got) = next(&mut ws, Duration::from_millis(300)).await {
        match got {
            Got::Json(v) if v["type"] == "output.delta" => {
                texts.push(v["payload"]["text"].as_str().unwrap().to_owned());
            }
            Got::Json(_) => {}
            Got::Audio { .. } => panic!("audio without audio.output"),
        }
    }
    assert_eq!(texts, ["Hel", "lo."]);

    // A runtime without a speech model refuses a client that requires speech.
    let bare = Runtime::new(Arc::new(FakeModel::echo(0)), Arc::new(NoHooks));
    let url = start(bare).await;
    let (_, refused) = connect(&url, &["audio.output"], &[]).await;
    assert_eq!(refused["payload"]["code"], "unsupported_required_feature");
}

#[tokio::test]
async fn a_failed_chunk_still_ends_and_the_next_one_is_spoken() {
    let speech = FakeSpeech {
        fail_marker: Some("FAIL".into()),
        ..FakeSpeech::default()
    };
    let model = FakeModel::new(vec![text_steps(&["Say FAIL now. ", "Then ok."])]);
    let runtime =
        Runtime::new(Arc::new(model), Arc::new(NoHooks)).with_speech(Arc::new(speech.clone()));
    let url = start(runtime).await;
    let (mut ws, welcome) = connect(&url, &["text.control", "audio.output"], &[]).await;
    send_json(&mut ws, say(&welcome, 1, "go")).await;
    let mut lasts = Vec::new();
    let mut totals: BTreeMap<u64, usize> = BTreeMap::new();
    while lasts.len() < 2 {
        if let Got::Audio {
            chunk_seq,
            last,
            samples,
            ..
        } = next(&mut ws, Duration::from_secs(5))
            .await
            .expect("timed out")
        {
            *totals.entry(chunk_seq).or_default() += samples;
            if last {
                lasts.push(chunk_seq);
            }
        }
    }
    assert_eq!(lasts, [1, 2]);
    assert_eq!(totals[&2], speech.samples_for("Then ok."));
}
