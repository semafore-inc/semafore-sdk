//! Gemini Live provider against a local WebSocket server that answers in binary JSON frames.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use semafore_models::{GeminiLive, RealtimeCommand, RealtimeEvent, RealtimeModel, RealtimeSetup};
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
            Message::Text(t) => return serde_json::from_str(t.as_str()).unwrap(),
            _ => continue,
        }
    }
}

/// Google's server sends JSON in binary frames.
async fn send(ws: &mut Ws, v: Value) {
    ws.send(Message::Binary(v.to_string().into_bytes().into()))
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_spoken_turn_round_trips() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new((String::new(), String::new())));
    let seen_srv = seen.clone();
    let server = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_hdr_async(tcp, |req: &Request, resp: Response| {
            let key = req
                .headers()
                .get("x-goog-api-key")
                .map(|v| v.to_str().unwrap().to_owned())
                .unwrap_or_default();
            *seen_srv.lock().unwrap() = (req.uri().to_string(), key);
            Ok(resp)
        })
        .await
        .unwrap();
        let setup = recv(&mut ws).await;
        send(&mut ws, json!({"setupComplete": {}})).await;
        let start = recv(&mut ws).await;
        let audio = recv(&mut ws).await;
        let end = recv(&mut ws).await;
        send(
            &mut ws,
            json!({"serverContent": {"inputTranscription": {"text": " book me in "}}}),
        )
        .await;
        let pcm: Vec<u8> = [5i16; 480].iter().flat_map(|s| s.to_le_bytes()).collect();
        send(
            &mut ws,
            json!({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": B64.encode(pcm)}}]}}}),
        )
        .await;
        send(
            &mut ws,
            json!({"serverContent": {"outputTranscription": {"text": "Sure."}}}),
        )
        .await;
        send(
            &mut ws,
            json!({"serverContent": {"generationComplete": true}}),
        )
        .await;
        send(&mut ws, json!({"serverContent": {"turnComplete": true}})).await;
        (setup, start, audio, end)
    });

    let model = GeminiLive::new(
        "gemini-4-live",
        format!("ws://{addr}/ws/live"),
        Some("g-test".into()),
    );
    let setup = RealtimeSetup {
        instructions: "Be brief.".into(),
        audio_output: true,
        ..Default::default()
    };
    let mut conn = model
        .connect(setup, CancellationToken::new())
        .await
        .unwrap();
    conn.commands
        .send(RealtimeCommand::UserAudio(vec![1, 2, 3]))
        .await
        .unwrap();
    conn.commands
        .send(RealtimeCommand::Respond { tag: 7 })
        .await
        .unwrap();
    let mut got = Vec::new();
    while let Some(ev) = conn.events.recv().await {
        let done = matches!(ev, RealtimeEvent::Done { .. });
        got.push(ev);
        if done {
            break;
        }
    }
    assert_eq!(
        got,
        vec![
            RealtimeEvent::InputTranscript("book me in".into()),
            RealtimeEvent::Audio {
                tag: 7,
                samples: vec![5; 480]
            },
            RealtimeEvent::Text {
                tag: 7,
                text: "Sure.".into()
            },
            RealtimeEvent::Done { tag: 7 },
        ]
    );
    let (setup, start, audio, end) = server.await.unwrap();
    let (uri, key) = seen.lock().unwrap().clone();
    assert_eq!(uri, "/ws/live", "the key never travels in the URL");
    assert_eq!(key, "g-test");
    assert_eq!(setup["setup"]["model"], "models/gemini-4-live");
    assert_eq!(start, json!({"realtimeInput": {"activityStart": {}}}));
    assert_eq!(audio["realtimeInput"]["audio"]["data"], "AQACAAMA");
    assert_eq!(end, json!({"realtimeInput": {"activityEnd": {}}}));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_close_during_setup_reports_the_reason_and_an_open_reply_fails_on_close() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        // First connection: refused during setup with a close reason.
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
        let _ = recv(&mut ws).await;
        let close = tokio_tungstenite::tungstenite::protocol::CloseFrame {
            code: tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Policy,
            reason: "API key not valid".into(),
        };
        let _ = ws.close(Some(close)).await;
        // Second connection: set up, then dropped while a reply is open.
        let (tcp, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
        let _ = recv(&mut ws).await;
        send(&mut ws, json!({"setupComplete": {}})).await;
        let _ = recv(&mut ws).await;
        drop(ws);
    });
    let model = GeminiLive::new(
        "gemini-4-live",
        format!("ws://{addr}/"),
        Some("g-secret".into()),
    );
    let err = match model
        .connect(RealtimeSetup::default(), CancellationToken::new())
        .await
    {
        Err(e) => e.to_string(),
        Ok(_) => panic!("connected"),
    };
    assert!(err.contains("API key not valid"), "{err}");
    assert!(!err.contains("g-secret") && !format!("{model:?}").contains("g-secret"));

    let mut conn = model
        .connect(RealtimeSetup::default(), CancellationToken::new())
        .await
        .unwrap();
    conn.commands
        .send(RealtimeCommand::UserText("hi".into()))
        .await
        .unwrap();
    conn.commands
        .send(RealtimeCommand::Respond { tag: 1 })
        .await
        .unwrap();
    let first = conn.events.recv().await.unwrap();
    assert!(
        matches!(first, RealtimeEvent::Failed { tag: 1, .. }),
        "{first:?}"
    );
    let second = conn.events.recv().await.unwrap();
    assert!(matches!(second, RealtimeEvent::Closed { .. }), "{second:?}");
}
