//! vLLM-Omni duplex provider against a local WebSocket server speaking the v0.32.0 duplex wire.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use semafore_models::{RealtimeCommand, RealtimeEvent, RealtimeModel, RealtimeSetup, VllmOmni};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
use tokio_util::sync::CancellationToken;

type Ws = tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>;

async fn recv(ws: &mut Ws) -> Value {
    loop {
        match ws.next().await.expect("open").expect("frame") {
            Message::Text(t) => {
                let v: Value = serde_json::from_str(t.as_str()).unwrap();
                if v["type"] != "session.heartbeat" {
                    return v;
                }
            }
            _ => continue,
        }
    }
}

async fn send(ws: &mut Ws, v: Value) {
    ws.send(Message::Text(v.to_string().into())).await.unwrap();
}

fn created() -> Value {
    json!({"type": "session.created", "resume_token": "rt_1", "session": {
        "id": "duplex-1", "state": "open",
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}, "sample_rate_hz": 16000},
                  "output": {"format": {"type": "audio/pcm", "rate": 24000}}},
        "capabilities": {"implementation_level": "model_native_duplex", "supports_audio_truncate": true,
                         "supports_session_resume": true}}})
}

fn pcm(samples: usize) -> String {
    B64.encode(
        std::iter::repeat_n(3i16, samples)
            .flat_map(|s| s.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
}

async fn until_done(conn: &mut semafore_models::RealtimeConnection) -> Vec<RealtimeEvent> {
    let mut got = Vec::new();
    while let Some(ev) = conn.events.recv().await {
        let done = matches!(ev, RealtimeEvent::Done { .. });
        got.push(ev);
        if done {
            break;
        }
    }
    got
}

#[tokio::test(flavor = "multi_thread")]
async fn turns_round_trip_and_history_follows_playback() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new((String::new(), String::new())));
    let seen_srv = seen.clone();
    let server = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_hdr_async(tcp, |req: &Request, resp: Response| {
            let auth = req
                .headers()
                .get("authorization")
                .map(|v| v.to_str().unwrap().to_owned())
                .unwrap_or_default();
            *seen_srv.lock().unwrap() = (req.uri().to_string(), auth);
            Ok(resp)
        })
        .await
        .unwrap();
        let mut log = vec![recv(&mut ws).await]; // session.update
        send(&mut ws, created()).await;
        // Turn 1: audio, commit, response.create.
        for _ in 0..3 {
            log.push(recv(&mut ws).await);
        }
        send(&mut ws, json!({"type": "response.created", "response_id": "resp_1", "response": {"status": "in_progress"}})).await;
        send(&mut ws, json!({"type": "response.output_audio.delta", "response_id": "resp_1", "item_id": "item_1", "delta": pcm(2400), "format": "pcm16", "sample_rate_hz": 24000})).await;
        send(&mut ws, json!({"type": "response.output_audio_transcript.delta", "response_id": "resp_1", "delta": "Hello."})).await;
        send(&mut ws, json!({"type": "response.done", "response_id": "resp_1", "response": {"status": "completed"}})).await;
        // Turn 2: the full ack for turn 1, the text item, response.create.
        for _ in 0..3 {
            log.push(recv(&mut ws).await);
        }
        send(
            &mut ws,
            json!({"type": "response.created", "response_id": "resp_2"}),
        )
        .await;
        send(&mut ws, json!({"type": "response.output_audio.delta", "response_id": "resp_2", "delta": pcm(24_000), "sample_rate_hz": 24000})).await;
        // Barge-in: cancel then a hard ack at the heard offset.
        log.push(recv(&mut ws).await);
        log.push(recv(&mut ws).await);
        send(&mut ws, json!({"type": "response.done", "response_id": "resp_2", "response": {"status": "cancelled", "status_details": {"reason": "client_cancelled"}}})).await;
        // Turn 3 is open when the engine ends the session.
        log.push(recv(&mut ws).await);
        send(
            &mut ws,
            json!({"type": "session.closed", "session_id": "duplex-1", "reason": "timeout"}),
        )
        .await;
        log
    });

    let model = VllmOmni::new(
        "openbmb/MiniCPM-o-4_5",
        format!("ws://{addr}/v1/realtime"),
        "0123abc",
        Some("vk-test".into()),
    )
    .unwrap();
    let setup = RealtimeSetup {
        instructions: "Be brief.".into(),
        audio_output: true,
        ..Default::default()
    };
    let mut conn = model
        .connect(setup, CancellationToken::new())
        .await
        .unwrap();
    let c = &conn.commands;
    c.send(RealtimeCommand::UserAudio(vec![1, 2, 3]))
        .await
        .unwrap();
    c.send(RealtimeCommand::Respond { tag: 1 }).await.unwrap();
    assert_eq!(
        until_done(&mut conn).await,
        vec![
            RealtimeEvent::Audio {
                tag: 1,
                samples: vec![3; 2400]
            },
            RealtimeEvent::Text {
                tag: 1,
                text: "Hello.".into()
            },
            RealtimeEvent::Done { tag: 1 },
        ]
    );
    let c = &conn.commands;
    c.send(RealtimeCommand::UserText("and tomorrow?".into()))
        .await
        .unwrap();
    c.send(RealtimeCommand::Respond { tag: 2 }).await.unwrap();
    let first = conn.events.recv().await.unwrap();
    assert!(
        matches!(first, RealtimeEvent::Audio { tag: 2, .. }),
        "{first:?}"
    );
    let c = &conn.commands;
    c.send(RealtimeCommand::Cancel { tag: 2 }).await.unwrap();
    c.send(RealtimeCommand::Truncate {
        tag: 2,
        played_ms: 400,
    })
    .await
    .unwrap();
    c.send(RealtimeCommand::Respond { tag: 3 }).await.unwrap();
    let mut rest = Vec::new();
    while let Some(ev) = conn.events.recv().await {
        let closed = matches!(ev, RealtimeEvent::Closed { .. });
        rest.push(ev);
        if closed {
            break;
        }
    }
    assert_eq!(
        rest,
        vec![
            RealtimeEvent::Failed {
                tag: 3,
                reason: "engine closed the session: timeout".into()
            },
            RealtimeEvent::Closed {
                reason: "engine closed the session: timeout".into()
            },
        ],
        "the cancelled reply reports nothing; the open one fails before Closed"
    );

    let log = server.await.unwrap();
    let (uri, auth) = seen.lock().unwrap().clone();
    assert_eq!(uri, "/v1/realtime?duplex=1");
    assert_eq!(auth, "Bearer vk-test");
    let session = &log[0]["session"];
    assert_eq!(log[0]["type"], "session.update");
    assert_eq!(session["model"], "openbmb/MiniCPM-o-4_5");
    assert_eq!(session["turn_detection"], Value::Null);
    assert_eq!(session["extra_body"]["auto_response"], false);
    assert_eq!(log[1]["type"], "input_audio_buffer.append");
    assert_eq!(log[1]["audio"], "AQACAAMA");
    assert_eq!(log[1]["sample_rate_hz"], 16000);
    assert_eq!(
        log[2],
        json!({"type": "input_audio_buffer.commit", "final": true})
    );
    assert_eq!(log[3]["type"], "response.create");
    assert_eq!(
        log[4],
        json!({"type": "playback.ack", "response_id": "resp_1", "played_ms": 100, "committed_ms": 100, "truncate": false})
    );
    assert_eq!(log[5]["item"]["content"][0]["text"], "and tomorrow?");
    assert_eq!(log[6]["type"], "response.create");
    assert_eq!(
        log[7],
        json!({"type": "response.cancel", "response_id": "resp_2"})
    );
    assert_eq!(
        log[8],
        json!({"type": "playback.ack", "response_id": "resp_2", "played_ms": 400, "committed_ms": 400, "truncate": true})
    );
    assert_eq!(log[9]["type"], "response.create");
}

#[tokio::test]
async fn an_engine_at_other_rates_is_refused_and_the_key_never_leaks() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
        let _ = recv(&mut ws).await;
        let mut c = created();
        c["session"]["audio"]["output"]["format"]["rate"] = json!(48000);
        send(&mut ws, c).await;
        // Second connection: the handshake is rejected with a flat error.
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
        let _ = recv(&mut ws).await;
        send(
            &mut ws,
            json!({"type": "error", "error": "Realtime API is not available", "code": "bad_mode"}),
        )
        .await;
    });
    let model = VllmOmni::new(
        "m",
        format!("ws://{addr}/v1/realtime"),
        "0123abc",
        Some("vk-secret".into()),
    )
    .unwrap();
    for expected in ["48000 Hz", "Realtime API is not available"] {
        let err = match model
            .connect(RealtimeSetup::default(), CancellationToken::new())
            .await
        {
            Err(e) => e.to_string(),
            Ok(_) => panic!("connected"),
        };
        assert!(err.contains(expected), "{err}");
        assert!(!err.contains("vk-secret"));
    }
    assert!(!format!("{model:?}").contains("vk-secret"));
}
