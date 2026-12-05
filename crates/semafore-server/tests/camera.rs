//! Camera stills end to end (`video.input`): image frames over WebSocket → accepted still in
//! `obs.<track>` and the image store → agent code (`SessionHandle::image`) and a vision model.

use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::binary::{self, ImageFrame};
use semafore_models::{BoxFuture, FakeModel, Role};
use semafore_server::*;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_tungstenite::tungstenite;

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// Bytes that pass the JPEG signature check; the runtime never decodes images.
fn jpeg(len: usize, fill: u8) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8, 0xFF, 0xE0];
    out.resize(len - 2, fill);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn still(binary_id: u16, seq: u32, captured_at_ms: u64, payload: &[u8]) -> Vec<u8> {
    binary::encode_image(&ImageFrame {
        binary_id,
        seq,
        captured_at_ms,
        payload,
    })
}

/// Watches `obs.camera` and records what `SessionHandle::image` returns for each change.
#[derive(Default)]
struct Watcher {
    seen: Mutex<Vec<(u64, u64, usize)>>,
}

impl AgentHooks for Watcher {
    fn watched(&self) -> Vec<String> {
        vec!["obs.camera".into()]
    }

    fn on_change(&self, change: Change, session: SessionHandle) -> BoxFuture<()> {
        let image = session.image("camera");
        let seq = change.value["track_seq"].as_u64().unwrap_or(0);
        if let Some(image) = image {
            self.seen
                .lock()
                .unwrap()
                .push((seq, image.seq, image.data.len()));
        }
        Box::pin(async {})
    }
}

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

async fn connect(model: FakeModel, hooks: Arc<dyn AgentHooks>, required: Value) -> (Ws, Value) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let runtime = Arc::new(Runtime::new(Arc::new(model), hooks));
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
            "required": required, "optional": []}}),
    )
    .await;
    let welcome = recv(&mut ws).await;
    assert_eq!(welcome["type"], "runtime.welcome", "{welcome}");
    (ws, welcome)
}

/// Sends a typed turn and returns the reply text.
async fn ask(ws: &mut Ws, welcome: &Value, seq: u64, text: &str) -> String {
    let obs = json!({"track_id": "user", "track_seq": seq, "captured_at": 0,
        "data": {"kind": "text", "text": text}});
    send_json(ws, frame(welcome, "observation.submit", obs, None)).await;
    let mut reply = String::new();
    loop {
        let f = recv(ws).await;
        match f["type"].as_str().unwrap() {
            "output.delta" => reply.push_str(f["payload"]["text"].as_str().unwrap()),
            "output.completed" => return reply,
            "runtime.error" => panic!("unexpected error {f}"),
            _ => {}
        }
    }
}

async fn wait_seen(hooks: &Watcher, n: usize) -> Vec<(u64, u64, usize)> {
    for _ in 0..200 {
        let seen = hooks.seen.lock().unwrap().clone();
        if seen.len() >= n {
            return seen;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("agent code saw {:?}", hooks.seen.lock().unwrap());
}

#[tokio::test]
async fn stills_reach_agent_code_and_a_vision_model() {
    let hooks = Arc::new(Watcher::default());
    let model = FakeModel::echo(1).with_vision(true);
    let (mut ws, welcome) = connect(
        model.clone(),
        hooks.clone(),
        json!(["text.control", "video.input"]),
    )
    .await;
    let limits = &welcome["payload"]["limits"];
    assert_eq!(limits["max_image_bytes"], 256 * 1024);
    assert_eq!(limits["max_image_tracks"], 1);

    let open = json!({"track_id": "camera", "binary_id": 2, "codec": "jpeg"});
    send_json(&mut ws, frame(&welcome, "track.open", open, Some("c1"))).await;
    assert_eq!(recv(&mut ws).await["payload"]["result"]["status"], "opened");

    // Refusals that keep the session: wrong format, unknown track, oversized still.
    let png = b"\x89PNG\r\n\x1a\nrest".to_vec();
    send_bin(&mut ws, still(2, 1, 0, &png)).await;
    let err = recv(&mut ws).await;
    assert_eq!(err["payload"]["code"], "invalid_track", "{err}");
    assert!(
        err["payload"]["message"]
            .as_str()
            .unwrap()
            .contains("not jpeg")
    );
    send_bin(&mut ws, still(9, 1, 0, &jpeg(100, 1))).await;
    assert_eq!(recv(&mut ws).await["payload"]["code"], "invalid_track");
    send_bin(&mut ws, still(2, 1, 0, &jpeg(300 * 1024, 1))).await;
    assert_eq!(recv(&mut ws).await["payload"]["code"], "frame_too_large");

    // A 48 KB still, larger than any control frame, is accepted and readable by agent code.
    let image = jpeg(48 * 1024, 0x5A);
    send_bin(&mut ws, still(2, 1, 1_000, &image)).await;
    let seen = wait_seen(&hooks, 1).await;
    assert_eq!(seen[0], (1, 1, image.len()));

    // The vision model sees the still on the user's turn; the prompt text only names it.
    assert_eq!(
        ask(&mut ws, &welcome, 1, "what do you see").await,
        "what do you see"
    );
    let request = model.requests().pop().unwrap();
    let user = request
        .messages
        .iter()
        .rev()
        .find(|m| m.role == Role::User)
        .unwrap();
    assert_eq!(user.content, "what do you see");
    assert_eq!(user.images.len(), 1);
    assert_eq!(user.images[0].media_type, "image/jpeg");
    assert_eq!(&*user.images[0].data, image.as_slice());
    let system = &request.messages[0];
    assert!(system.content.contains("obs.camera"), "{}", system.content);
    assert!(system.content.contains("\"kind\":\"image\""));
    assert!(
        system.content.len() < 2_000,
        "image bytes stay out of the prompt text"
    );

    // A still sent too soon after the last is dropped under the budget, never shown.
    send_bin(&mut ws, still(2, 2, 1_100, &jpeg(1_000, 0x11))).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(hooks.seen.lock().unwrap().len(), 1);

    // Closing the track forgets its stills: later turns carry no image.
    send_json(
        &mut ws,
        frame(
            &welcome,
            "track.close",
            json!({"track_id": "camera"}),
            Some("c2"),
        ),
    )
    .await;
    assert_eq!(recv(&mut ws).await["payload"]["result"]["status"], "closed");
    ask(&mut ws, &welcome, 2, "and now").await;
    let request = model.requests().pop().unwrap();
    assert!(request.messages.iter().all(|m| m.images.is_empty()));
}

#[tokio::test]
async fn stills_without_vision_or_negotiation() {
    // A model without vision gets no images, though agent code still reads the still.
    let hooks = Arc::new(Watcher::default());
    let model = FakeModel::echo(1);
    let (mut ws, welcome) = connect(
        model.clone(),
        hooks.clone(),
        json!(["text.control", "video.input"]),
    )
    .await;
    let open = json!({"track_id": "camera", "binary_id": 2, "codec": "jpeg"});
    send_json(&mut ws, frame(&welcome, "track.open", open, Some("c1"))).await;
    recv(&mut ws).await;
    send_bin(&mut ws, still(2, 1, 0, &jpeg(2_000, 3))).await;
    wait_seen(&hooks, 1).await;
    ask(&mut ws, &welcome, 1, "hi").await;
    assert!(
        model
            .requests()
            .iter()
            .flat_map(|r| &r.messages)
            .all(|m| m.images.is_empty())
    );

    // Without video.input, an image frame is refused as an invalid frame.
    let (mut ws, _) = connect(
        FakeModel::echo(1),
        Arc::new(NoHooks),
        json!(["text.control"]),
    )
    .await;
    send_bin(&mut ws, still(2, 1, 0, &jpeg(2_000, 3))).await;
    assert_eq!(recv(&mut ws).await["payload"]["code"], "invalid_frame");
}
