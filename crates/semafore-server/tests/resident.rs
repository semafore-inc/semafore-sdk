//! Resident sessions behind the gateway (ADR-077): lifecycle commands, hand-over between
//! data sockets, replay after reattach, grace expiry.

use futures_util::{SinkExt, StreamExt};
use semafore_models::FakeModel;
use semafore_server::*;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_tungstenite::tungstenite::{self, client::IntoClientRequest};

const SID: &str = "0123456789abcdef0123456789abcdef";

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// Serves an echo agent (`delay_ms` per word); returns the address.
async fn start_server(delay_ms: u64, grace: Duration) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let runtime = Runtime::new(Arc::new(FakeModel::echo(delay_ms)), Arc::new(NoHooks))
        .with_resident_grace(grace);
    tokio::spawn(serve(
        listener,
        Arc::new(runtime),
        tokio_util::sync::CancellationToken::new(),
    ));
    addr.to_string()
}

/// Posts a lifecycle command; returns the status code and body.
async fn command(addr: &str, body: &str) -> (u16, String) {
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {RESIDENT_CONTROL_PATH} HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\n\
         content-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    sock.write_all(req.as_bytes()).await.unwrap();
    let mut buf = String::new();
    sock.read_to_string(&mut buf).await.unwrap();
    let status = buf[9..12].parse().unwrap();
    let body = buf.split("\r\n\r\n").nth(1).unwrap_or("").to_owned();
    (status, body)
}

async fn lifecycle(addr: &str, action: &str, epoch: u64) -> (u16, String) {
    let cmd = json!({"action": action, "session_id": SID, "attachment_epoch": epoch});
    command(addr, &cmd.to_string()).await
}

async fn connect(addr: &str, epoch: u64) -> Ws {
    let mut req = format!("ws://{addr}/agent").into_client_request().unwrap();
    req.headers_mut()
        .insert(RESIDENT_SESSION_HEADER, SID.parse().unwrap());
    req.headers_mut()
        .insert(RESIDENT_EPOCH_HEADER, epoch.to_string().parse().unwrap());
    let mut ws = tokio_tungstenite::connect_async(req).await.unwrap().0;
    let hello = json!({"v": "1.0", "type": "runtime.hello", "payload": {
        "versions": ["1.0"], "required": ["text.control"],
        "optional": ["task.status", "resident.reattach"]}});
    send(&mut ws, hello).await;
    ws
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
            .expect("timed out")
            .expect("socket ended")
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

async fn until(ws: &mut Ws, kind: &str) -> Vec<Value> {
    let mut out = Vec::new();
    loop {
        let f = recv(ws).await;
        let done = f["type"] == kind;
        out.push(f);
        if done {
            return out;
        }
    }
}

fn say(epoch: u64, seq: u64, text: &str) -> Value {
    json!({"v": "1.0", "type": "observation.submit", "session_id": SID, "attachment_epoch": epoch,
           "payload": {"track_id": "user", "track_seq": seq, "captured_at": seq,
                       "data": {"kind": "text", "text": text}}})
}

fn replay(epoch: u64, after: u64) -> Value {
    json!({"v": "1.0", "type": "runtime.replay", "session_id": SID, "attachment_epoch": epoch,
           "command_window": "cw_1", "command_id": format!("replay_{epoch}_{after}"),
           "payload": {"after_server_seq": after}})
}

#[tokio::test]
async fn a_lost_transport_reattaches_at_the_next_epoch_and_replays_what_it_missed() {
    let addr = start_server(30, Duration::from_secs(30)).await;
    let (status, body) = lifecycle(&addr, "start", 1).await;
    assert_eq!(status, 200);
    let receipt: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        receipt,
        json!({"action": "start", "session_id": SID, "attachment_epoch": 1})
    );

    let mut ws = connect(&addr, 1).await;
    let welcome = recv(&mut ws).await;
    assert_eq!(welcome["type"], "runtime.welcome");
    assert!(
        welcome["payload"]["features"]
            .as_array()
            .unwrap()
            .contains(&json!("resident.reattach"))
    );
    send(&mut ws, say(1, 1, "one")).await;
    let first = until(&mut ws, "output.completed").await;
    let cursor = first.last().unwrap()["server_seq"].as_u64().unwrap();

    // A long reply is streaming when the client's transport drops.
    send(&mut ws, say(1, 2, "a b c d e f g h i j k l m n o p")).await;
    let delta = until(&mut ws, "output.delta").await;
    assert!(!delta.is_empty());
    drop(ws);

    let (status, _) = lifecycle(&addr, "detach", 1).await;
    assert_eq!(status, 200, "detach confirms once the old socket stopped");
    // Only the next epoch may reattach.
    assert_eq!(lifecycle(&addr, "reattach", 3).await.0, 409);
    assert_eq!(lifecycle(&addr, "reattach", 2).await.0, 200);

    // The superseded attachment cannot connect again.
    let mut stale = connect(&addr, 1).await;
    let err = recv(&mut stale).await;
    assert_eq!(err["payload"]["code"], "stale_attachment");

    let mut ws = connect(&addr, 2).await;
    let welcome = recv(&mut ws).await;
    assert_eq!(welcome["type"], "runtime.welcome");
    assert_eq!(welcome["session_id"], SID);
    assert_eq!(welcome["attachment_epoch"], 2);

    // Replay from the last event the client applied: the rest of the cut-off reply, its
    // invalidation by detach, never anything twice and never the welcome.
    send(&mut ws, replay(2, cursor)).await;
    let replayed = until(&mut ws, "command.ack").await;
    let ack = replayed.last().unwrap();
    assert_eq!(ack["payload"]["result"]["status"], "replayed");
    let events = &replayed[..replayed.len() - 1];
    assert_eq!(
        ack["payload"]["result"]["count"].as_u64().unwrap(),
        events.len() as u64
    );
    let seqs: Vec<u64> = events
        .iter()
        .map(|f| f["server_seq"].as_u64().unwrap())
        .collect();
    assert!(seqs.windows(2).all(|w| w[0] < w[1]), "{seqs:?}");
    assert!(seqs.iter().all(|s| *s > cursor));
    assert!(events.iter().all(|f| f["attachment_epoch"] == 2));
    assert!(events.iter().all(|f| f["type"] != "runtime.welcome"));
    assert!(events.iter().any(|f| f["type"] == "output.delta"));
    let invalidated = events
        .iter()
        .find(|f| f["type"] == "output.invalidated")
        .expect("the reply nobody heard is invalidated");
    assert_eq!(invalidated["payload"]["reason"], "detached");
    assert!(events.iter().all(|f| f["type"] != "output.completed"));

    // The session goes on at the new epoch.
    send(&mut ws, say(2, 3, "two")).await;
    let reply = until(&mut ws, "output.completed").await;
    assert!(reply.iter().any(|f| f["type"] == "output.delta"));

    // End closes it; a repeated end is confirmed again.
    assert_eq!(lifecycle(&addr, "end", 2).await.0, 200);
    assert_eq!(lifecycle(&addr, "end", 2).await.0, 200);
    let closed = loop {
        let f = recv(&mut ws).await;
        if f["type"] == "close" {
            break f;
        }
    };
    assert_eq!(closed["type"], "close");
    assert_eq!(lifecycle(&addr, "reattach", 3).await.0, 409);
}

#[tokio::test]
async fn without_detach_or_reattach_the_session_ends_after_the_grace_period() {
    let addr = start_server(1, Duration::from_millis(200)).await;
    assert_eq!(lifecycle(&addr, "start", 1).await.0, 200);
    let mut ws = connect(&addr, 1).await;
    assert_eq!(recv(&mut ws).await["type"], "runtime.welcome");
    drop(ws);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(lifecycle(&addr, "detach", 1).await.0, 409);
    let mut ws = connect(&addr, 1).await;
    assert_eq!(recv(&mut ws).await["payload"]["code"], "stale_attachment");
    // End of an expired session is still confirmed (gateways reconcile).
    assert_eq!(lifecycle(&addr, "end", 1).await.0, 200);

    // A detached session that is never reattached ends too.
    let addr = start_server(1, Duration::from_millis(200)).await;
    assert_eq!(lifecycle(&addr, "start", 1).await.0, 200);
    let mut ws = connect(&addr, 1).await;
    assert_eq!(recv(&mut ws).await["type"], "runtime.welcome");
    drop(ws);
    assert_eq!(lifecycle(&addr, "detach", 1).await.0, 200);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(lifecycle(&addr, "reattach", 2).await.0, 409);
}

#[tokio::test]
async fn lifecycle_commands_are_checked() {
    let addr = start_server(1, Duration::from_secs(30)).await;
    assert_eq!(command(&addr, "{not json").await.0, 400);
    let unknown = json!({"action": "pause", "session_id": SID, "attachment_epoch": 1});
    assert_eq!(command(&addr, &unknown.to_string()).await.0, 400);
    let extra = json!({"action": "start", "session_id": SID, "attachment_epoch": 1, "x": 1});
    assert_eq!(command(&addr, &extra.to_string()).await.0, 400);
    assert_eq!(lifecycle(&addr, "start", 0).await.0, 400);
    assert_eq!(lifecycle(&addr, "start", 2).await.0, 409);
    assert_eq!(lifecycle(&addr, "reattach", 2).await.0, 410);
    assert_eq!(lifecycle(&addr, "end", 1).await.0, 409);

    assert_eq!(lifecycle(&addr, "start", 1).await.0, 200);
    // A retried start before any socket is the same command.
    assert_eq!(lifecycle(&addr, "start", 1).await.0, 200);
    let mut ws = connect(&addr, 1).await;
    assert_eq!(recv(&mut ws).await["type"], "runtime.welcome");
    assert_eq!(lifecycle(&addr, "start", 1).await.0, 409);

    // A second socket for the same attachment is refused.
    let mut twin = connect(&addr, 1).await;
    assert_eq!(recv(&mut twin).await["payload"]["code"], "stale_attachment");

    // Gateway playback accounting is not offered.
    let playback = json!({"action": "detach", "session_id": SID, "attachment_epoch": 1,
                          "playback": {"accepted_through": 1, "played_through": 1}});
    assert_eq!(command(&addr, &playback.to_string()).await.0, 422);

    // Detach waits for the socket to stop writing; while it stays open, it is not confirmed.
    assert_eq!(lifecycle(&addr, "detach", 1).await.0, 409);
    send(&mut ws, say(1, 1, "still here")).await;
    assert_eq!(
        until(&mut ws, "output.completed").await.last().unwrap()["type"],
        "output.completed"
    );
    assert_eq!(lifecycle(&addr, "end", 2).await.0, 409);
    assert_eq!(lifecycle(&addr, "end", 1).await.0, 200);
}

#[tokio::test]
async fn an_attachment_without_a_start_command_is_an_ordinary_session() {
    let addr = start_server(1, Duration::from_secs(30)).await;
    let mut ws = connect(&addr, 4).await;
    let welcome = recv(&mut ws).await;
    assert_eq!(welcome["attachment_epoch"], 4);
    drop(ws);
    tokio::time::sleep(Duration::from_millis(50)).await;
    // Nothing was registered, so there is nothing to detach.
    assert_eq!(lifecycle(&addr, "detach", 4).await.0, 409);
}

#[tokio::test]
async fn detach_waits_for_the_old_socket_to_stop_writing() {
    let addr = start_server(1, Duration::from_secs(30)).await;
    assert_eq!(lifecycle(&addr, "start", 1).await.0, 200);
    let mut ws = connect(&addr, 1).await;
    assert_eq!(recv(&mut ws).await["type"], "runtime.welcome");
    // The gateway may send detach while the runtime's side of the socket is still closing.
    let pending = tokio::spawn({
        let addr = addr.clone();
        async move { lifecycle(&addr, "detach", 1).await.0 }
    });
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        !pending.is_finished(),
        "detach must not confirm while the socket is open"
    );
    drop(ws);
    assert_eq!(pending.await.unwrap(), 200);
    assert_eq!(lifecycle(&addr, "reattach", 2).await.0, 200);
}
