//! World models end to end (`world.stream`): frames over WebSocket, latest-wins actions,
//! reset fencing episodes, pause, refusals, and a model that cannot connect.

use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::binary;
use semafore_models::world::{
    FakeWorld, WorldCapabilities, WorldConnection, WorldFormat, WorldModel, WorldSetup,
};
use semafore_models::{BoxFuture, FakeModel, ModelError};
use semafore_server::*;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio_tungstenite::tungstenite;
use tokio_util::sync::CancellationToken;

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// One message: JSON or a world frame `(episode, seq, action_seq)`.
#[derive(Debug)]
enum Msg {
    Json(Value),
    Frame(u64, u64, Option<u64>),
}

async fn next(ws: &mut Ws) -> Msg {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("timed out")
            .unwrap()
            .unwrap();
        match msg {
            tungstenite::Message::Text(t) => return Msg::Json(serde_json::from_str(&t).unwrap()),
            tungstenite::Message::Binary(b) => {
                let f = binary::decode_world(&b).expect("a world frame");
                assert_eq!(f.binary_id, WORLD_BINARY_ID);
                // Every world here is a FakeWorld: its pixel repeats the header, so the payload
                // arrived intact and belongs to this frame.
                let byte = |n: u64| (n % 256) as u8;
                let pixel = [
                    byte(f.episode),
                    byte(f.seq),
                    byte(f.action_seq.unwrap_or(0)),
                ];
                assert_eq!(f.payload, pixel);
                return Msg::Frame(f.episode, f.seq, f.action_seq);
            }
            _ => {}
        }
    }
}

async fn json_of(ws: &mut Ws, kind: &str) -> Value {
    loop {
        if let Msg::Json(v) = next(ws).await
            && v["type"] == kind
        {
            return v;
        }
    }
}

/// The first frame within 5 s for which `ok` holds.
async fn frame_where(
    ws: &mut Ws,
    ok: impl Fn(u64, u64, Option<u64>) -> bool,
) -> (u64, u64, Option<u64>) {
    let wait = async {
        loop {
            if let Msg::Frame(e, s, a) = next(ws).await
                && ok(e, s, a)
            {
                return (e, s, a);
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(5), wait)
        .await
        .expect("no matching world frame within 5 s")
}

async fn send_json(ws: &mut Ws, v: Value) {
    ws.send(tungstenite::Message::Text(v.to_string().into()))
        .await
        .unwrap();
}

fn command(welcome: &Value, kind: &str, payload: Value, id: &str) -> Value {
    json!({"v": "1.0", "type": kind, "session_id": welcome["session_id"],
        "attachment_epoch": welcome["attachment_epoch"], "payload": payload,
        "command_window": welcome["payload"]["command_window"]["id"], "command_id": id})
}

async fn connect(world: Arc<dyn WorldModel>, required: Value) -> (Ws, Value) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let runtime = Runtime::new(Arc::new(FakeModel::echo(1)), Arc::new(NoHooks)).with_world(world);
    tokio::spawn(serve(listener, Arc::new(runtime), CancellationToken::new()));
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/agent"))
        .await
        .unwrap();
    send_json(
        &mut ws,
        json!({"v": "1.0", "type": "runtime.hello", "payload": {"versions": ["1.0"],
            "required": required, "optional": []}}),
    )
    .await;
    let welcome = json_of(&mut ws, "runtime.welcome").await;
    (ws, welcome)
}

#[tokio::test]
async fn frames_follow_actions_resets_and_pauses() {
    let world = FakeWorld::new(50);
    let (mut ws, welcome) = connect(
        Arc::new(world.clone()),
        json!(["text.control", "world.stream"]),
    )
    .await;
    let w = &welcome["payload"]["world"];
    assert_eq!(w["binary_id"], WORLD_BINARY_ID, "{welcome}");
    assert_eq!(
        (w["codec"].as_str(), w["fps"].as_u64()),
        (Some("rgb24"), Some(50))
    );
    assert_eq!(w["capabilities"]["reset"], true);
    let status = json_of(&mut ws, "world.status").await;
    assert_eq!(status["payload"], json!({"episode": 1, "state": "running"}));

    // Frames of episode 1 before any action; the fake encodes [episode, seq, action_seq].
    let (e, s, a) = frame_where(&mut ws, |_, _, _| true).await;
    assert_eq!((e, a), (1, None));
    assert!(s >= 1);

    // An action shows up in later frames' headers (latest wins).
    send_json(
        &mut ws,
        command(
            &welcome,
            "world.action",
            json!({"action_seq": 1, "value": {"move": "left"}}),
            "a1",
        ),
    )
    .await;
    let (_, _, a) = frame_where(&mut ws, |_, _, a| a.is_some()).await;
    assert_eq!(a, Some(1));
    send_json(
        &mut ws,
        command(
            &welcome,
            "world.action",
            json!({"action_seq": 5, "value": {"move": "right"}}),
            "a2",
        ),
    )
    .await;
    frame_where(&mut ws, |_, _, a| a == Some(5)).await;

    // A stale action is refused and changes nothing.
    send_json(
        &mut ws,
        command(
            &welcome,
            "world.action",
            json!({"action_seq": 4, "value": {}}),
            "a3",
        ),
    )
    .await;
    let err = json_of(&mut ws, "runtime.error").await;
    assert_eq!(err["payload"]["code"], "invalid_world_command", "{err}");

    // Reset: the status names episode 2, the model gets the prompt, and once a frame of
    // episode 2 arrives no frame of episode 1 follows.
    send_json(
        &mut ws,
        command(
            &welcome,
            "world.control",
            json!({"op": "reset", "prompt": "a beach", "seed": 3}),
            "r1",
        ),
    )
    .await;
    let status = json_of(&mut ws, "world.status").await;
    assert_eq!(status["payload"], json!({"episode": 2, "state": "running"}));
    let (e, s, _) = frame_where(&mut ws, |e, _, _| e == 2).await;
    assert_eq!(e, 2);
    assert!(s <= 3, "episode 2 restarts its frame count, got {s}");
    for _ in 0..10 {
        let (e, _, _) = frame_where(&mut ws, |_, _, _| true).await;
        assert_eq!(e, 2, "a frame of an older episode followed the reset");
    }
    let last = world.setups().last().cloned().unwrap();
    assert_eq!(
        (last.prompt.as_deref(), last.seed),
        (Some("a beach"), Some(3))
    );

    // Pause: at most the frames already in flight arrive, then nothing for a while.
    send_json(
        &mut ws,
        command(&welcome, "world.control", json!({"op": "pause"}), "p1"),
    )
    .await;
    let status = json_of(&mut ws, "world.status").await;
    assert_eq!(status["payload"]["state"], "paused");
    let mut after_pause = 0;
    let quiet = tokio::time::timeout(Duration::from_millis(300), async {
        loop {
            if let Msg::Frame(..) = next(&mut ws).await {
                after_pause += 1;
            }
        }
    })
    .await;
    assert!(quiet.is_err());
    assert!(after_pause <= 3, "{after_pause} frames after pause");

    send_json(
        &mut ws,
        command(&welcome, "world.control", json!({"op": "resume"}), "p2"),
    )
    .await;
    assert_eq!(
        json_of(&mut ws, "world.status").await["payload"]["state"],
        "running"
    );
    frame_where(&mut ws, |e, _, _| e == 2).await;
}

#[tokio::test]
async fn without_the_feature_there_is_no_stream() {
    let (mut ws, welcome) = connect(Arc::new(FakeWorld::new(50)), json!(["text.control"])).await;
    assert!(welcome["payload"].get("world").is_none(), "{welcome}");
    send_json(
        &mut ws,
        command(
            &welcome,
            "world.action",
            json!({"action_seq": 1, "value": {}}),
            "a1",
        ),
    )
    .await;
    let err = json_of(&mut ws, "runtime.error").await;
    assert_eq!(err["payload"]["code"], "invalid_world_command");
    // No frame arrives.
    let got = tokio::time::timeout(Duration::from_millis(200), async {
        loop {
            if let Msg::Frame(..) = next(&mut ws).await {
                return;
            }
        }
    })
    .await;
    assert!(got.is_err(), "a world frame arrived without world.stream");
}

/// A fake world that applies each reset 200 ms late, so it keeps generating frames of the
/// old episode after the runtime accepted the reset, as a remote model would.
#[derive(Clone)]
struct Laggy(FakeWorld);

impl WorldModel for Laggy {
    fn name(&self) -> &str {
        "laggy"
    }
    fn format(&self) -> WorldFormat {
        self.0.format()
    }
    fn capabilities(&self) -> WorldCapabilities {
        self.0.capabilities()
    }
    fn connect(
        &self,
        setup: WorldSetup,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<WorldConnection, ModelError>> {
        let inner = self.0.connect(setup, cancel);
        Box::pin(async move {
            let conn = inner.await?;
            let (control, mut rx) = tokio::sync::mpsc::channel(16);
            let forward = conn.control;
            tokio::spawn(async move {
                while let Some(c) = rx.recv().await {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    if forward.send(c).await.is_err() {
                        return;
                    }
                }
            });
            Ok(WorldConnection {
                actions: conn.actions,
                control,
                events: conn.events,
            })
        })
    }
}

#[tokio::test]
async fn frames_of_an_old_episode_are_fenced_after_reset() {
    let (mut ws, welcome) = connect(
        Arc::new(Laggy(FakeWorld::new(100))),
        json!(["world.stream"]),
    )
    .await;
    frame_where(&mut ws, |e, _, _| e == 1).await;
    send_json(
        &mut ws,
        command(&welcome, "world.control", json!({"op": "reset"}), "r1"),
    )
    .await;
    // Wait for the reset's status, then count every frame for 400 ms: the model still sends
    // episode 1 for 200 ms, and none of it may arrive (two may already have been in flight).
    loop {
        match next(&mut ws).await {
            Msg::Json(v) if v["type"] == "world.status" => break,
            _ => {}
        }
    }
    let mut old = 0;
    let mut new = 0;
    let _ = tokio::time::timeout(Duration::from_millis(400), async {
        loop {
            if let Msg::Frame(e, ..) = next(&mut ws).await {
                if e == 1 { old += 1 } else { new += 1 }
            }
        }
    })
    .await;
    assert!(old <= 2, "{old} frames of the old episode after the reset");
    assert!(new >= 5, "only {new} frames of the new episode");
}

/// A world model whose connection always fails.
struct Unreachable;

impl WorldModel for Unreachable {
    fn name(&self) -> &str {
        "unreachable"
    }
    fn format(&self) -> WorldFormat {
        FakeWorld::new(10).format
    }
    fn capabilities(&self) -> WorldCapabilities {
        WorldCapabilities::default()
    }
    fn connect(
        &self,
        _setup: WorldSetup,
        _cancel: CancellationToken,
    ) -> BoxFuture<Result<WorldConnection, ModelError>> {
        Box::pin(async { Err(ModelError::Request("no route to the world".into())) })
    }
}

#[tokio::test]
async fn a_model_that_cannot_connect_closes_the_stream() {
    let (mut ws, welcome) = connect(Arc::new(Unreachable), json!(["world.stream"])).await;
    assert_eq!(
        json_of(&mut ws, "world.status").await["payload"]["state"],
        "running"
    );
    let closed = json_of(&mut ws, "world.status").await;
    assert_eq!(closed["payload"]["state"], "closed", "{closed}");
    assert!(
        closed["payload"]["reason"]
            .as_str()
            .unwrap()
            .contains("no route")
    );
    // Reset is refused twice over: this model cannot reset, and it has closed.
    send_json(
        &mut ws,
        command(&welcome, "world.control", json!({"op": "reset"}), "r1"),
    )
    .await;
    let err = json_of(&mut ws, "runtime.error").await;
    assert_eq!(err["payload"]["code"], "invalid_world_command");
}
