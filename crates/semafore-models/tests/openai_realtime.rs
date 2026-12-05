//! OpenAI Realtime provider against a local WebSocket server speaking the GA event shapes.

use futures_util::{SinkExt, StreamExt};
use semafore_models::{
    OpenAiRealtime, RealtimeCommand, RealtimeEvent, RealtimeModel, RealtimeSetup, ToolSpec,
};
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

async fn send(ws: &mut Ws, v: Value) {
    ws.send(Message::Text(v.to_string().into())).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_spoken_turn_round_trips_with_the_ga_event_shapes() {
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
        send(
            &mut ws,
            json!({"type": "session.created", "session": {"id": "sess_1"}}),
        )
        .await;
        let update = recv(&mut ws).await;
        // Audio in: appended then committed.
        let append = recv(&mut ws).await;
        let commit = recv(&mut ws).await;
        let create = recv(&mut ws).await;
        let event_id = create["event_id"].as_str().unwrap().to_owned();
        send(&mut ws, json!({"type": "conversation.item.input_audio_transcription.completed", "item_id": "u1", "content_index": 0, "transcript": " book me in "})).await;
        send(&mut ws, json!({"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}})).await;
        send(&mut ws, json!({"type": "response.output_item.added", "response_id": "resp_1", "output_index": 0, "item": {"id": "item_a", "type": "message", "role": "assistant"}})).await;
        send(&mut ws, json!({"type": "response.output_audio_transcript.delta", "response_id": "resp_1", "item_id": "item_a", "delta": "Sure."})).await;
        let pcm: Vec<u8> = [7i16; 2400].iter().flat_map(|s| s.to_le_bytes()).collect();
        use base64::Engine as _;
        let b64 = base64::engine::general_purpose::STANDARD.encode(pcm);
        send(&mut ws, json!({"type": "response.output_audio.delta", "response_id": "resp_1", "item_id": "item_a", "delta": b64})).await;
        send(
            &mut ws,
            json!({"type": "response.done", "response": {"id": "resp_1", "status": "completed"}}),
        )
        .await;
        let truncate = recv(&mut ws).await;
        (update, append, commit, create, event_id, truncate)
    });

    let model = OpenAiRealtime::new(
        "gpt-realtime",
        format!("ws://{addr}/v1/realtime"),
        Some("sk-test".into()),
    );
    let setup = RealtimeSetup {
        instructions: "Be brief.".into(),
        tools: vec![ToolSpec {
            name: "book".into(),
            description: "Book a slot".into(),
            parameters: json!({"type": "object"}),
        }],
        voice: Some("marin".into()),
        audio_output: true,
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
        .send(RealtimeCommand::Respond { tag: 5 })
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
            RealtimeEvent::Text {
                tag: 5,
                text: "Sure.".into()
            },
            RealtimeEvent::Audio {
                tag: 5,
                samples: vec![7; 2400]
            },
            RealtimeEvent::Done { tag: 5 },
        ]
    );
    conn.commands
        .send(RealtimeCommand::Truncate {
            tag: 5,
            played_ms: 0,
        })
        .await
        .unwrap();

    let (update, append, commit, create, event_id, truncate) = server.await.unwrap();
    let (uri, auth) = seen.lock().unwrap().clone();
    assert_eq!(uri, "/v1/realtime?model=gpt-realtime");
    assert_eq!(auth, "Bearer sk-test");
    let session = &update["session"];
    assert_eq!(update["type"], "session.update");
    assert_eq!(session["type"], "realtime");
    assert_eq!(session["instructions"], "Be brief.");
    assert_eq!(session["output_modalities"], json!(["audio"]));
    assert_eq!(session["audio"]["input"]["turn_detection"], Value::Null);
    assert_eq!(
        session["audio"]["input"]["format"],
        json!({"type": "audio/pcm", "rate": 24000})
    );
    assert_eq!(session["audio"]["output"]["voice"], "marin");
    assert_eq!(session["tools"][0]["type"], "function");
    assert_eq!(session["tools"][0]["name"], "book");
    assert_eq!(append["type"], "input_audio_buffer.append");
    assert_eq!(append["audio"], "AQACAAMA");
    assert_eq!(commit["type"], "input_audio_buffer.commit");
    assert_eq!(create["type"], "response.create");
    assert!(!event_id.is_empty());
    assert_eq!(truncate["type"], "conversation.item.truncate");
    assert_eq!(truncate["item_id"], "item_a");
    assert_eq!(truncate["audio_end_ms"], 0);
}

#[tokio::test]
async fn a_refused_handshake_reports_the_status_without_the_key() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let _ = tokio_tungstenite::accept_hdr_async(tcp, |_: &Request, _: Response| {
            let mut resp = tokio_tungstenite::tungstenite::http::Response::new(None);
            *resp.status_mut() = tokio_tungstenite::tungstenite::http::StatusCode::UNAUTHORIZED;
            Err(resp)
        })
        .await;
    });
    let model = OpenAiRealtime::new(
        "gpt-realtime",
        format!("ws://{addr}/v1/realtime"),
        Some("sk-secret".into()),
    );
    let err = match model
        .connect(RealtimeSetup::default(), CancellationToken::new())
        .await
    {
        Err(e) => e.to_string(),
        Ok(_) => panic!("connected"),
    };
    assert!(err.contains("401"), "{err}");
    assert!(!err.contains("sk-secret"));
    assert!(!format!("{model:?}").contains("sk-secret"));
}
