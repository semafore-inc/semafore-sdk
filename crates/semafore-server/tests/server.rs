use futures_util::{SinkExt, StreamExt};
use semafore_core::protocol::*;
use semafore_core::reducer::{Event, SessionConfig, TaskOutcome, TaskSpec};
use semafore_core::task::{Lane, Survives};
use semafore_models::{
    BoxFuture, ChatModel, FakeModel, FakeStep, OpenAiCompatible, ToolCall, ToolSpec,
};
use semafore_server::*;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::{self, client::IntoClientRequest};

const SID: &str = "sess_t";

fn opts() -> SessionOptions {
    SessionOptions::new(SessionConfig::new(SID))
}

fn client(command_id: Option<&str>, body: ClientMessage) -> Event {
    Event::Client {
        frame: ClientFrame {
            v: PROTOCOL_VERSION.into(),
            session_id: SID.into(),
            attachment_epoch: 1,
            command_window: command_id.map(|_| "cw_1".into()),
            command_id: command_id.map(str::to_owned),
            body,
        },
    }
}

fn observe(track: &str, seq: u64, data: ObservationData) -> ClientMessage {
    ClientMessage::ObservationSubmit(ObservationSubmit {
        track_id: track.into(),
        track_seq: seq,
        captured_at: seq,
        data,
    })
}

fn say(seq: u64, text: &str) -> Event {
    client(
        None,
        observe("user", seq, ObservationData::Text { text: text.into() }),
    )
}

/// Reads frames until one satisfies `stop`, returning all of them.
async fn until(
    frames: &mut mpsc::Receiver<ServerFrame>,
    stop: impl Fn(&ServerFrame) -> bool,
) -> Vec<ServerFrame> {
    let mut out = Vec::new();
    loop {
        let f = tokio::time::timeout(Duration::from_secs(10), frames.recv())
            .await
            .expect("timed out waiting for a frame")
            .expect("session ended");
        let done = stop(&f);
        out.push(f);
        if done {
            return out;
        }
    }
}

fn is(kind: &'static str) -> impl Fn(&ServerFrame) -> bool {
    move |f| f.body.type_name() == kind
}

fn text_of(frames: &[ServerFrame]) -> String {
    frames
        .iter()
        .filter_map(|f| match &f.body {
            ServerMessage::OutputDelta(d) => Some(d.text.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn text_turn_streams_and_completes() {
    let mut s = start_session(opts(), Arc::new(FakeModel::echo(10)), Arc::new(NoHooks));
    assert_eq!(
        s.frames.recv().await.unwrap().body.type_name(),
        "runtime.welcome"
    );
    s.events.send(say(1, "hello there friend")).await.unwrap();
    let frames = until(&mut s.frames, is("output.completed")).await;
    assert_eq!(text_of(&frames), "hello there friend");

    // The second turn's prompt carries the first exchange.
    s.events.send(say(2, "again")).await.unwrap();
    let frames = until(&mut s.frames, is("output.completed")).await;
    assert_eq!(text_of(&frames), "again");
    s.close();
    assert_eq!(s.task.await.unwrap(), SessionExit::Closed);
}

#[tokio::test(start_paused = true)]
async fn interrupt_invalidates_and_fences_late_chunks() {
    let mut s = start_session(opts(), Arc::new(FakeModel::echo(100)), Arc::new(NoHooks));
    s.frames.recv().await.unwrap();
    s.events
        .send(say(1, "one two three four five six seven"))
        .await
        .unwrap();
    let frames = until(&mut s.frames, is("output.delta")).await;
    let ServerMessage::OutputDelta(first) = &frames.last().unwrap().body else {
        unreachable!()
    };
    let generation = first.generation;
    s.events
        .send(client(
            Some("cmd_1"),
            ClientMessage::InteractionInterrupt(InteractionInterrupt { generation }),
        ))
        .await
        .unwrap();
    let frames = until(&mut s.frames, is("command.ack")).await;
    assert!(frames.iter().any(|f| matches!(&f.body,
        ServerMessage::OutputInvalidated(i) if i.generation == generation && i.reason == InvalidationReason::UserInterrupt)));
    // Let the (cancelled) model run long past its script: nothing from the old generation arrives.
    tokio::time::sleep(Duration::from_secs(2)).await;
    while let Ok(f) = s.frames.try_recv() {
        assert!(
            !matches!(&f.body, ServerMessage::OutputDelta(d) if d.generation == generation),
            "stale delta after invalidation: {f:?}"
        );
    }
}

struct Lookup;

impl AgentHooks for Lookup {
    fn tools(&self) -> Vec<ToolSpec> {
        vec![ToolSpec {
            name: "lookup".into(),
            description: "find an object".into(),
            parameters: json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        }]
    }

    fn call_tool(&self, call: ToolCall, _: SessionHandle) -> BoxFuture<Result<Value, String>> {
        Box::pin(async move {
            let args: Value = serde_json::from_str(&call.arguments).map_err(|e| e.to_string())?;
            Ok(json!(format!(
                "a blue {}",
                args["q"].as_str().unwrap_or("?")
            )))
        })
    }
}

#[tokio::test(start_paused = true)]
async fn model_tool_round_trip() {
    let model = FakeModel::new(vec![
        vec![FakeStep::ToolCall {
            name: "lookup".into(),
            arguments: json!({"q": "cup"}),
        }],
        vec![FakeStep::Text {
            text: "Found: {tool}".into(),
            delay_ms: 5,
        }],
    ]);
    let mut s = start_session(opts(), Arc::new(model.clone()), Arc::new(Lookup));
    s.frames.recv().await.unwrap();
    s.events.send(say(1, "what is this?")).await.unwrap();
    let frames = until(&mut s.frames, is("output.completed")).await;
    assert_eq!(text_of(&frames), "Found: a blue cup");
    assert_eq!(model.calls(), 2);
}

/// Spawns an identification task whenever the camera key changes.
struct Identify;

impl AgentHooks for Identify {
    fn watched(&self) -> Vec<String> {
        vec!["obs.camera".into()]
    }

    fn on_change(&self, change: Change, session: SessionHandle) -> BoxFuture<()> {
        Box::pin(async move {
            let object = change.value["data"]["value"]["object"].clone();
            session
                .spawn(TaskSpec {
                    name: "identify".into(),
                    reads: vec![change.key],
                    lane: Lane::Background,
                    deadline_ms: Some(5_000),
                    survives: Survives::Interrupt,
                    args: json!({"object": object}),
                })
                .unwrap();
        })
    }

    fn run_task(&self, task: TaskRun, _: SessionHandle) -> BoxFuture<TaskOutcome> {
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            TaskOutcome::Commit {
                key: "scene.identified".into(),
                value: json!(format!("a {}", task.args["object"].as_str().unwrap_or("?"))),
            }
        })
    }
}

fn camera(seq: u64, object: &str) -> Event {
    client(
        None,
        observe(
            "camera",
            seq,
            ObservationData::Json {
                value: json!({"object": object}),
            },
        ),
    )
}

#[tokio::test(start_paused = true)]
async fn perception_change_spawns_a_fenced_task() {
    let mut s = start_session(opts(), Arc::new(FakeModel::echo(0)), Arc::new(Identify));
    s.frames.recv().await.unwrap();
    s.events.send(camera(1, "mug")).await.unwrap();
    let frames = until(
        &mut s.frames,
        |f| matches!(&f.body, ServerMessage::TaskStatus(t) if t.state.is_terminal()),
    )
    .await;
    let last = frames.last().unwrap();
    assert!(matches!(&last.body, ServerMessage::TaskStatus(t) if t.state == TaskState::Accepted));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(s.handle.get("scene.identified"), Some(json!("a mug")));

    // A newer frame while the task runs makes its result obsolete, and the newer task wins.
    s.events.send(camera(2, "bowl")).await.unwrap();
    until(
        &mut s.frames,
        |f| matches!(&f.body, ServerMessage::TaskStatus(t) if t.state == TaskState::Running),
    )
    .await;
    s.events.send(camera(3, "plate")).await.unwrap();
    let frames = until(
        &mut s.frames,
        |f| matches!(&f.body, ServerMessage::TaskStatus(t) if t.state == TaskState::Accepted),
    )
    .await;
    assert!(frames.iter().any(
        |f| matches!(&f.body, ServerMessage::TaskStatus(t) if t.state == TaskState::Obsolete)
    ));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(s.handle.get("scene.identified"), Some(json!("a plate")));
}

#[tokio::test]
async fn model_failure_is_reported_without_provider_body() {
    // Nothing listens on this port, so the request fails to connect.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let model = OpenAiCompatible::new("m", format!("http://{addr}/v1"), None).unwrap();
    let mut s = start_session(opts(), Arc::new(model), Arc::new(NoHooks));
    s.frames.recv().await.unwrap();
    s.events.send(say(1, "hi")).await.unwrap();
    let frames = until(&mut s.frames, is("runtime.error")).await;
    let ServerMessage::RuntimeError(err) = &frames.last().unwrap().body else {
        unreachable!()
    };
    assert_eq!(err.code, ErrorCode::ModelFailed);
    assert_eq!(err.retry, RetryScope::SameCommand);
}

#[tokio::test(start_paused = true)]
async fn slow_client_is_disconnected_with_control_overflow() {
    let mut o = opts();
    o.outbound_capacity = 8;
    let s = start_session(o, Arc::new(FakeModel::echo(0)), Arc::new(NoHooks));
    // Never read frames; each observation produces several.
    for seq in 1..=20 {
        if s.events.send(say(seq, "a b c d")).await.is_err() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(s.task.await.unwrap(), SessionExit::ControlOverflow);
}

// ---- WebSocket ---------------------------------------------------------------------------

async fn start_server(model: Arc<dyn ChatModel>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let runtime = Arc::new(Runtime::new(model, Arc::new(NoHooks)));
    tokio::spawn(serve(
        listener,
        runtime,
        tokio_util::sync::CancellationToken::new(),
    ));
    format!("ws://{addr}/agent")
}

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn connect(url: &str, headers: &[(&'static str, &str)]) -> Ws {
    let mut req = url.into_client_request().unwrap();
    for (k, v) in headers {
        req.headers_mut().insert(*k, v.parse().unwrap());
    }
    tokio_tungstenite::connect_async(req).await.unwrap().0
}

async fn send(ws: &mut Ws, v: Value) {
    ws.send(tungstenite::Message::Text(v.to_string().into()))
        .await
        .unwrap();
}

async fn recv(ws: &mut Ws) -> Value {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        match msg {
            tungstenite::Message::Text(t) => return serde_json::from_str(t.as_str()).unwrap(),
            tungstenite::Message::Close(c) => {
                return json!({"type": "close", "reason": c.map(|c| c.reason.to_string())});
            }
            _ => continue,
        }
    }
}

fn hello(required: &[&str]) -> Value {
    json!({"v": "1.0", "type": "runtime.hello",
           "payload": {"versions": ["1.0"], "required": required, "optional": ["task.status"]}})
}

#[tokio::test]
async fn websocket_session_uses_gateway_headers_and_streams_output() {
    let url = start_server(Arc::new(FakeModel::echo(1))).await;
    let mut ws = connect(
        &url,
        &[
            (RESIDENT_SESSION_HEADER, "sess_gw"),
            (RESIDENT_EPOCH_HEADER, "3"),
        ],
    )
    .await;
    send(&mut ws, hello(&["text.control"])).await;
    let welcome = recv(&mut ws).await;
    assert_eq!(welcome["type"], "runtime.welcome");
    assert_eq!(welcome["session_id"], "sess_gw");
    assert_eq!(welcome["attachment_epoch"], 3);
    send(
        &mut ws,
        json!({"v": "1.0", "type": "observation.submit", "session_id": "sess_gw",
        "attachment_epoch": 3, "payload": {"track_id": "user", "track_seq": 1, "captured_at": 0,
        "data": {"kind": "text", "text": "hi there"}}}),
    )
    .await;
    let mut text = String::new();
    loop {
        let f = recv(&mut ws).await;
        match f["type"].as_str().unwrap() {
            "output.delta" => text.push_str(f["payload"]["text"].as_str().unwrap()),
            "output.completed" => break,
            _ => {}
        }
    }
    assert_eq!(text, "hi there");

    // A stale attachment is refused.
    send(
        &mut ws,
        json!({"v": "1.0", "type": "interaction.interrupt", "session_id": "sess_gw",
        "attachment_epoch": 2, "payload": {"generation": 1}}),
    )
    .await;
    let err = recv(&mut ws).await;
    assert_eq!(err["payload"]["code"], "stale_attachment");

    // Binary and malformed frames get typed errors and the session continues.
    ws.send(tungstenite::Message::Binary(vec![1, 2, 3].into()))
        .await
        .unwrap();
    assert_eq!(recv(&mut ws).await["payload"]["code"], "invalid_frame");
    ws.send(tungstenite::Message::Text("{not json".into()))
        .await
        .unwrap();
    assert_eq!(recv(&mut ws).await["payload"]["code"], "invalid_frame");
    let big = "x".repeat(20_000);
    ws.send(tungstenite::Message::Text(big.into()))
        .await
        .unwrap();
    assert_eq!(recv(&mut ws).await["payload"]["code"], "frame_too_large");
}

#[tokio::test]
async fn websocket_refuses_unsupported_required_feature_and_missing_hello() {
    let url = start_server(Arc::new(FakeModel::echo(0))).await;
    let mut ws = connect(&url, &[]).await;
    send(&mut ws, hello(&["audio.duplex"])).await;
    let err = recv(&mut ws).await;
    assert_eq!(err["type"], "runtime.error");
    assert_eq!(err["payload"]["code"], "unsupported_required_feature");
    assert_eq!(recv(&mut ws).await["reason"], "negotiation_refused");

    let mut ws = connect(&url, &[]).await;
    send(&mut ws, json!({"v": "1.0", "type": "task.cancel"})).await;
    let err = recv(&mut ws).await;
    assert_eq!(err["payload"]["code"], "invalid_frame");
    assert!(err["session_id"].as_str().unwrap().starts_with("sess_"));
}

#[tokio::test]
async fn health_endpoint_answers() {
    let url = start_server(Arc::new(FakeModel::echo(0))).await;
    let addr = url.trim_start_matches("ws://").trim_end_matches("/agent");
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    sock.write_all(b"GET /health HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut buf = String::new();
    sock.read_to_string(&mut buf).await.unwrap();
    assert!(buf.starts_with("HTTP/1.1 200"));
    assert!(buf.ends_with("ok"));
}

/// Streams three fixed chunks and records every prompt it is given.
struct Recorder {
    prompts: std::sync::Mutex<Vec<Vec<semafore_models::ChatMessage>>>,
    /// Pause between chunks.
    gap: Duration,
}

impl Recorder {
    fn new(gap_ms: u64) -> Arc<Self> {
        Arc::new(Self {
            prompts: Default::default(),
            gap: Duration::from_millis(gap_ms),
        })
    }
}

impl ChatModel for Recorder {
    fn name(&self) -> &str {
        "recorder"
    }
    fn capabilities(&self) -> semafore_models::Capabilities {
        semafore_models::Capabilities {
            streaming: true,
            tool_calls: false,
            cancel: true,
            vision: false,
        }
    }
    fn stream(
        &self,
        request: semafore_models::ChatRequest,
        events: mpsc::Sender<semafore_models::ModelEvent>,
        _cancel: tokio_util::sync::CancellationToken,
    ) -> BoxFuture<Result<(), semafore_models::ModelError>> {
        self.prompts.lock().unwrap().push(request.messages);
        let gap = self.gap;
        Box::pin(async move {
            for t in ["Once", " upon", " a time"] {
                tokio::time::sleep(gap).await;
                let _ = events
                    .send(semafore_models::ModelEvent::Text(t.into()))
                    .await;
            }
            Ok(())
        })
    }
}

fn playback_opts() -> SessionOptions {
    let mut o = opts();
    o.config.features.push(FEATURE_PLAYBACK_ACK.into());
    o
}

fn played(generation: u64, start: u64, end: u64) -> Event {
    client(
        None,
        ClientMessage::PlaybackAck(PlaybackAck {
            output_id: "out_1".into(),
            generation,
            chunk_start_seq: start,
            chunk_end_seq: end,
        }),
    )
}

/// Conversation turns (role, text) of the last prompt, without the system message.
fn last_turns(model: &Recorder) -> Vec<(semafore_models::Role, String)> {
    let prompts = model.prompts.lock().unwrap();
    prompts
        .last()
        .unwrap()
        .iter()
        .filter(|m| m.role != semafore_models::Role::System)
        .map(|m| (m.role, m.content.clone()))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn interrupt_while_playing_keeps_only_the_heard_prefix() {
    use semafore_models::Role::{Assistant, User};
    let model = Recorder::new(0);
    let mut s = start_session(playback_opts(), model.clone(), Arc::new(NoHooks));
    s.frames.recv().await.unwrap();
    s.events.send(say(1, "tell me a story")).await.unwrap();
    let frames = until(&mut s.frames, is("output.completed")).await;
    assert_eq!(text_of(&frames), "Once upon a time");

    // The client played two of three chunks, then the user interrupted.
    s.events.send(played(1, 1, 2)).await.unwrap();
    s.events
        .send(client(
            Some("cmd_1"),
            ClientMessage::InteractionInterrupt(InteractionInterrupt { generation: 1 }),
        ))
        .await
        .unwrap();
    let frames = until(&mut s.frames, is("command.ack")).await;
    let inv = frames
        .iter()
        .find_map(|f| match &f.body {
            ServerMessage::OutputInvalidated(i) => Some(i.clone()),
            _ => None,
        })
        .expect("output.invalidated");
    assert_eq!(inv.last_sent_chunk_seq, Some(3));
    assert_eq!(inv.last_played_chunk_seq, Some(2));

    s.events.send(say(2, "go on")).await.unwrap();
    until(&mut s.frames, is("output.completed")).await;
    assert_eq!(
        last_turns(&model),
        vec![
            (User, "tell me a story".into()),
            (Assistant, "Once upon…".into()),
            (User, "go on".into()),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn superseded_reply_lands_before_the_new_turn_and_drops_when_unheard() {
    use semafore_models::Role::User;
    let model = Recorder::new(0);
    let mut s = start_session(playback_opts(), model.clone(), Arc::new(NoHooks));
    s.frames.recv().await.unwrap();
    s.events.send(say(1, "tell me a story")).await.unwrap();
    until(&mut s.frames, is("output.completed")).await;

    // Nothing was played when the next turn arrived: the reply never reached the user.
    s.events.send(say(2, "actually, never mind")).await.unwrap();
    let frames = until(&mut s.frames, is("output.completed")).await;
    assert!(frames.iter().any(|f| matches!(&f.body,
        ServerMessage::OutputInvalidated(i)
            if i.reason == InvalidationReason::Superseded && i.last_played_chunk_seq == Some(0))));
    assert_eq!(
        last_turns(&model),
        vec![
            (User, "tell me a story".into()),
            (User, "actually, never mind".into()),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn without_playback_ack_history_keeps_what_was_sent() {
    use semafore_models::Role::{Assistant, User};
    let model = Recorder::new(0);
    let mut s = start_session(opts(), model.clone(), Arc::new(NoHooks));
    s.frames.recv().await.unwrap();
    s.events.send(say(1, "tell me a story")).await.unwrap();
    until(&mut s.frames, is("output.completed")).await;
    s.events.send(played(1, 1, 1)).await.unwrap();
    let frames = until(&mut s.frames, is("runtime.error")).await;
    let ServerMessage::RuntimeError(e) = &frames.last().unwrap().body else {
        unreachable!()
    };
    assert_eq!(e.code, ErrorCode::InvalidPlaybackAck);

    s.events.send(say(2, "go on")).await.unwrap();
    until(&mut s.frames, is("output.completed")).await;
    assert_eq!(
        last_turns(&model),
        vec![
            (User, "tell me a story".into()),
            (Assistant, "Once upon a time".into()),
            (User, "go on".into()),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn reply_superseded_mid_stream_precedes_the_new_turn_trimmed_to_played() {
    use semafore_models::Role::{Assistant, User};
    let model = Recorder::new(100);
    let mut s = start_session(playback_opts(), model.clone(), Arc::new(NoHooks));
    s.frames.recv().await.unwrap();
    s.events.send(say(1, "tell me a story")).await.unwrap();
    until(
        &mut s.frames,
        |f| matches!(&f.body, ServerMessage::OutputDelta(d) if d.chunk_seq == 2),
    )
    .await;
    s.events.send(played(1, 1, 1)).await.unwrap();
    s.events.send(say(2, "go on")).await.unwrap();
    let frames = until(&mut s.frames, is("output.completed")).await;
    assert!(frames.iter().any(|f| matches!(&f.body,
        ServerMessage::OutputInvalidated(i)
            if i.reason == InvalidationReason::Superseded
                && i.last_sent_chunk_seq == Some(2)
                && i.last_played_chunk_seq == Some(1))));
    assert_eq!(
        last_turns(&model),
        vec![
            (User, "tell me a story".into()),
            (Assistant, "Once…".into()),
            (User, "go on".into()),
        ]
    );
}
