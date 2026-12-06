//! Durable actions over a real WebSocket (`action.proposal`): a scripted model proposes, the
//! client relays a decision the backend signed, the action runs once, and every state change
//! reaches the client and the store.

use futures_util::{SinkExt, StreamExt};
use semafore_actions::decision::{Decision, DecisionVerifier, Verdict, public_key, sign};
use semafore_actions::fake::FakeProvider;
use semafore_actions::store::SqliteStore;
use semafore_actions::{
    ActionState, ActionStore, EffectError, EffectOutcome, EffectRequest, Executor, Idempotency,
    Policy, Readback, Scope,
};
use semafore_models::{BoxFuture, FakeModel, FakeStep};
use semafore_server::*;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

const SECRET: [u8; 32] = [3; 32];

fn scope() -> Scope {
    Scope {
        tenant: "tenant_1".into(),
        app: "app_1".into(),
        revision: "rev_1".into(),
    }
}

struct Booking {
    fx: Arc<FakeProvider>,
}

impl AgentHooks for Booking {
    fn actions(&self) -> Vec<ActionSpec> {
        let params = json!({"type": "object", "properties": {
            "table": {"type": "integer", "minimum": 1}, "time": {"type": "string"}},
            "required": ["table", "time"], "additionalProperties": false});
        vec![
            ActionSpec {
                name: "book_table".into(),
                description: "Book a table".into(),
                parameters: params,
                schema_version: 1,
                policy: Policy::Confirm,
                depends_on: vec!["obs.chat".into()],
                idempotency: Idempotency::None,
            },
            ActionSpec {
                name: "save_note".into(),
                description: "Save a note".into(),
                parameters: json!({"type": "object", "properties": {"text": {"type": "string"}},
                    "required": ["text"]}),
                schema_version: 1,
                policy: Policy::Permit {
                    policy_version: "notes-v1".into(),
                },
                depends_on: Vec::new(),
                idempotency: Idempotency::None,
            },
        ]
    }

    fn execute_action(
        &self,
        request: EffectRequest,
        _session: SessionHandle,
    ) -> BoxFuture<Result<EffectOutcome, EffectError>> {
        let fx = self.fx.clone();
        Box::pin(async move { fx.execute(request).await })
    }

    fn readback_action(&self, _: String, key: String, _: SessionHandle) -> BoxFuture<Readback> {
        let fx = self.fx.clone();
        Box::pin(async move { fx.readback(&key).await })
    }
}

struct Setup {
    addr: std::net::SocketAddr,
    ws: Ws,
    welcome: Value,
    store: Arc<SqliteStore>,
    fx: Arc<FakeProvider>,
}

async fn setup(model: FakeModel, optional: &[&str]) -> Setup {
    let fx = Arc::new(FakeProvider::new(Idempotency::None));
    let store = Arc::new(SqliteStore::in_memory().unwrap());
    let verifier =
        DecisionVerifier::from_config(&format!("backend={}", public_key(&SECRET))).unwrap();
    let runtime = Runtime::new(Arc::new(model), Arc::new(Booking { fx: fx.clone() }))
        .with_actions(Actions::new(store.clone(), verifier, scope()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(
        listener,
        Arc::new(runtime),
        tokio_util::sync::CancellationToken::new(),
    ));
    let (ws, welcome) = connect(addr, optional).await;
    Setup {
        addr,
        ws,
        welcome,
        store,
        fx,
    }
}

async fn connect(addr: std::net::SocketAddr, optional: &[&str]) -> (Ws, Value) {
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/agent"))
        .await
        .unwrap();
    send(
        &mut ws,
        json!({"v": "1.0", "type": "runtime.hello", "payload": {"versions": ["1.0"],
            "required": ["text.control"], "optional": optional}}),
    )
    .await;
    let welcome = next(&mut ws).await;
    assert_eq!(welcome["type"], "runtime.welcome", "{welcome}");
    (ws, welcome)
}

async fn send(ws: &mut Ws, v: Value) {
    ws.send(Message::Text(v.to_string().into())).await.unwrap();
}

async fn next(ws: &mut Ws) -> Value {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .expect("timed out")
            .unwrap()
            .unwrap();
        if let Message::Text(t) = msg {
            return serde_json::from_str(t.as_str()).unwrap();
        }
    }
}

/// Frames up to and including the first one `stop` accepts.
async fn until(ws: &mut Ws, stop: impl Fn(&Value) -> bool) -> Vec<Value> {
    let mut seen = Vec::new();
    loop {
        let f = next(ws).await;
        let done = stop(&f);
        seen.push(f);
        if done {
            return seen;
        }
    }
}

fn frame(welcome: &Value, kind: &str, payload: Value, command: &str) -> Value {
    json!({"v": "1.0", "type": kind, "session_id": welcome["session_id"],
        "attachment_epoch": welcome["attachment_epoch"], "payload": payload,
        "command_window": welcome["payload"]["command_window"]["id"], "command_id": command})
}

fn say(welcome: &Value, seq: u64, text: &str) -> Value {
    frame(
        welcome,
        "observation.submit",
        json!({"track_id": "chat", "track_seq": seq, "captured_at": seq,
            "data": {"kind": "text", "text": text}}),
        &format!("say_{seq}"),
    )
}

fn of_type<'a>(frames: &'a [Value], kind: &str) -> Vec<&'a Value> {
    frames.iter().filter(|f| f["type"] == kind).collect()
}

fn status_is(state: &'static str) -> impl Fn(&Value) -> bool {
    move |f| f["type"] == "action.status" && f["payload"]["state"] == state
}

/// What the customer backend does: check the arguments it was shown against the digest, then
/// sign a one-use decision for exactly that proposal.
fn backend_decision(proposed: &Value, id: &str, verdict: Verdict) -> String {
    let p = &proposed["payload"];
    assert_eq!(
        semafore_actions::digest(&p["arguments"]),
        p["argument_digest"],
        "the backend recomputes the digest from the arguments"
    );
    let decision = Decision {
        decision_id: id.into(),
        proposal_id: p["proposal_id"].as_str().unwrap().into(),
        digest: p["argument_digest"].as_str().unwrap().into(),
        principal: "user_9".into(),
        tenant: "tenant_1".into(),
        app: "app_1".into(),
        revision: "rev_1".into(),
        policy_version: "confirm-v1".into(),
        verdict,
        expires_at_ms: u64::MAX / 2,
    };
    sign(&decision, "backend", &SECRET).unwrap()
}

fn booking_model() -> FakeModel {
    FakeModel::new(vec![
        vec![FakeStep::ToolCall {
            name: "book_table".into(),
            arguments: json!({"time": "19:30", "table": 4}),
        }],
        vec![FakeStep::Text {
            text: "{tool}".into(),
            delay_ms: 0,
        }],
    ])
}

#[tokio::test]
async fn confirmed_action_runs_once_after_a_signed_decision() {
    let Setup {
        mut ws,
        welcome,
        store,
        fx,
        ..
    } = setup(booking_model(), &["action.proposal"]).await;
    let features = welcome["payload"]["features"].as_array().unwrap();
    assert!(features.contains(&json!("action.proposal")));

    send(&mut ws, say(&welcome, 1, "book table 4 at half seven")).await;
    let frames = until(&mut ws, |f| f["type"] == "output.completed").await;
    let proposed = of_type(&frames, "action.proposed")[0].clone();
    let p = &proposed["payload"];
    assert_eq!(p["name"], "book_table");
    assert_eq!(p["policy"], "confirm");
    assert_eq!(p["arguments"], json!({"table": 4, "time": "19:30"}));
    let awaiting = of_type(&frames, "action.status");
    assert_eq!(awaiting[0]["payload"]["state"], "awaiting_confirmation");
    let reply: String = of_type(&frames, "output.delta")
        .iter()
        .map(|f| f["payload"]["text"].as_str().unwrap())
        .collect();
    assert!(reply.contains("awaiting_confirmation"), "{reply}");
    assert!(fx.calls().is_empty(), "nothing runs before the decision");

    // A token the backend did not sign is refused.
    let forged = sign(
        &serde_json::from_value(json!({"decision_id": "d0", "proposal_id": p["proposal_id"],
            "digest": p["argument_digest"], "principal": "x", "tenant": "tenant_1", "app": "app_1",
            "revision": "rev_1", "policy_version": "v", "verdict": "approve",
            "expires_at_ms": u64::MAX / 2}))
        .unwrap(),
        "backend",
        &[9; 32],
    )
    .unwrap();
    send(
        &mut ws,
        frame(
            &welcome,
            "action.decide",
            json!({"token": forged}),
            "dec_forged",
        ),
    )
    .await;
    let refused = until(&mut ws, |f| f["type"] == "runtime.error").await;
    let err = &refused.last().unwrap()["payload"];
    assert_eq!(
        (err["code"].as_str(), err["message"].as_str()),
        (Some("invalid_decision"), Some("decision_bad_signature"))
    );

    let token = backend_decision(&proposed, "dec_1", Verdict::Approve);
    send(
        &mut ws,
        frame(&welcome, "action.decide", json!({"token": token}), "dec_1"),
    )
    .await;
    let frames = until(&mut ws, status_is("succeeded")).await;
    let ack = of_type(&frames, "command.ack")[0];
    assert_eq!(ack["payload"]["result"]["status"], "received");
    let states: Vec<_> = of_type(&frames, "action.status")
        .iter()
        .map(|f| f["payload"]["state"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(states, ["authorized", "succeeded"]);
    let done = &frames.last().unwrap()["payload"];
    let action_id = done["action_id"].as_str().unwrap();
    let record = store.get(action_id).unwrap().unwrap();
    assert_eq!(record.state, ActionState::Succeeded);
    assert_eq!(done["result"], fx.effect(&record.effect_key).unwrap());
    assert_eq!(fx.calls().len(), 1);
    assert_eq!(
        fx.calls()[0].arguments,
        json!({"table": 4, "time": "19:30"})
    );

    // Relaying the same decision again changes nothing and runs nothing.
    send(
        &mut ws,
        frame(
            &welcome,
            "action.decide",
            json!({"token": token}),
            "dec_1_again",
        ),
    )
    .await;
    until(&mut ws, status_is("succeeded")).await;
    assert_eq!(fx.calls().len(), 1);
}

#[tokio::test]
async fn a_new_user_turn_cancels_a_pending_confirmation_that_depended_on_it() {
    let Setup {
        mut ws,
        welcome,
        fx,
        ..
    } = setup(booking_model(), &["action.proposal"]).await;
    send(&mut ws, say(&welcome, 1, "book table 4")).await;
    let frames = until(&mut ws, |f| f["type"] == "output.completed").await;
    let proposed = of_type(&frames, "action.proposed")[0].clone();
    send(&mut ws, say(&welcome, 2, "actually, wait")).await;
    let frames = until(&mut ws, status_is("cancelled")).await;
    assert_eq!(
        frames.last().unwrap()["payload"]["reason"],
        "intent_changed"
    );
    let token = backend_decision(&proposed, "dec_late", Verdict::Approve);
    send(
        &mut ws,
        frame(
            &welcome,
            "action.decide",
            json!({"token": token}),
            "dec_late",
        ),
    )
    .await;
    let frames = until(&mut ws, |f| f["type"] == "runtime.error").await;
    assert_eq!(
        frames.last().unwrap()["payload"]["message"],
        "decision refused: not_awaiting_confirmation"
    );
    assert!(fx.calls().is_empty());
}

#[tokio::test]
async fn permitted_action_runs_at_once_and_the_model_hears_the_outcome() {
    let model = FakeModel::new(vec![
        vec![FakeStep::ToolCall {
            name: "save_note".into(),
            arguments: json!({"text": "buy milk"}),
        }],
        vec![FakeStep::Text {
            text: "{tool}".into(),
            delay_ms: 0,
        }],
    ]);
    let Setup {
        mut ws,
        welcome,
        fx,
        ..
    } = setup(model, &["action.proposal"]).await;
    send(&mut ws, say(&welcome, 1, "note: buy milk")).await;
    let frames = until(&mut ws, |f| f["type"] == "output.completed").await;
    let states: Vec<_> = of_type(&frames, "action.status")
        .iter()
        .map(|f| f["payload"]["state"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(states, ["authorized", "succeeded"]);
    let reply: String = of_type(&frames, "output.delta")
        .iter()
        .map(|f| f["payload"]["text"].as_str().unwrap())
        .collect();
    assert!(reply.contains("\"state\":\"succeeded\""), "{reply}");
    assert_eq!(fx.calls().len(), 1);
}

#[tokio::test]
async fn invalid_arguments_never_reach_the_store() {
    let model = FakeModel::new(vec![
        vec![FakeStep::ToolCall {
            name: "book_table".into(),
            arguments: json!({"table": 0, "time": "19:30"}),
        }],
        vec![FakeStep::Text {
            text: "{tool}".into(),
            delay_ms: 0,
        }],
    ]);
    let Setup {
        mut ws,
        welcome,
        store,
        ..
    } = setup(model, &["action.proposal"]).await;
    send(&mut ws, say(&welcome, 1, "book table zero")).await;
    let frames = until(&mut ws, |f| f["type"] == "output.completed").await;
    assert!(of_type(&frames, "action.proposed").is_empty());
    let reply: String = of_type(&frames, "output.delta")
        .iter()
        .map(|f| f["payload"]["text"].as_str().unwrap())
        .collect();
    assert!(
        reply.contains("arguments.table is below its minimum"),
        "{reply}"
    );
    let session = welcome["session_id"].as_str().unwrap();
    assert!(store.session_actions(session).unwrap().is_empty());
}

#[tokio::test]
async fn closing_the_session_cancels_unconfirmed_actions() {
    let Setup {
        mut ws,
        welcome,
        store,
        ..
    } = setup(booking_model(), &["action.proposal"]).await;
    send(&mut ws, say(&welcome, 1, "book table 4")).await;
    until(&mut ws, |f| f["type"] == "output.completed").await;
    ws.close(None).await.unwrap();
    let session = welcome["session_id"].as_str().unwrap().to_owned();
    for _ in 0..100 {
        let actions = store.session_actions(&session).unwrap();
        if actions[0].state == ActionState::Cancelled {
            assert_eq!(actions[0].reason.as_deref(), Some("session_ended"));
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the action was not cancelled when the session ended");
}

#[tokio::test]
async fn decide_without_the_feature_is_refused() {
    let Setup {
        mut ws, welcome, ..
    } = setup(booking_model(), &[]).await;
    let features = welcome["payload"]["features"].as_array().unwrap();
    assert!(!features.contains(&json!("action.proposal")));
    send(
        &mut ws,
        frame(
            &welcome,
            "action.decide",
            json!({"token": "sfd1.x.y.z"}),
            "d",
        ),
    )
    .await;
    let frames = until(&mut ws, |f| f["type"] == "command.ack").await;
    assert_eq!(
        of_type(&frames, "runtime.error")[0]["payload"]["code"],
        "invalid_decision"
    );
}

#[tokio::test]
async fn a_decision_cannot_be_relayed_through_another_session() {
    let Setup {
        addr,
        mut ws,
        welcome,
        fx,
        ..
    } = setup(booking_model(), &["action.proposal"]).await;
    send(&mut ws, say(&welcome, 1, "book table 4")).await;
    let frames = until(&mut ws, |f| f["type"] == "output.completed").await;
    let proposed = of_type(&frames, "action.proposed")[0].clone();
    let token = backend_decision(&proposed, "dec_1", Verdict::Approve);
    let (mut other, other_welcome) = connect(addr, &["action.proposal"]).await;
    send(
        &mut other,
        frame(
            &other_welcome,
            "action.decide",
            json!({"token": token}),
            "steal",
        ),
    )
    .await;
    let frames = until(&mut other, |f| f["type"] == "runtime.error").await;
    assert_eq!(
        frames.last().unwrap()["payload"]["message"],
        "decision_unknown_proposal"
    );
    assert!(fx.calls().is_empty());
}
