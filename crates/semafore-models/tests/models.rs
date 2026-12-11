use semafore_models::*;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

fn user(text: &str) -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMessage::new(Role::User, text)],
        ..Default::default()
    }
}

async fn collect(
    model: &dyn ChatModel,
    req: ChatRequest,
    cancel: CancellationToken,
) -> (Vec<ModelEvent>, Result<(), ModelError>) {
    let (tx, mut rx) = mpsc::channel(64);
    let fut = model.stream(req, tx, cancel);
    let handle = tokio::spawn(fut);
    let mut out = Vec::new();
    while let Some(e) = rx.recv().await {
        out.push(e);
    }
    (out, handle.await.unwrap())
}

#[test]
fn sse_parser_assembles_text_and_split_tool_calls() {
    let mut p = openai_sse();
    let stream = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"na\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"me\\\":\\\"x\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    );
    // Feed in awkward 7-byte pieces to exercise line reassembly.
    let mut events = Vec::new();
    for piece in stream.as_bytes().chunks(7) {
        events.extend(p.feed(piece).unwrap());
    }
    events.extend(p.finish());
    assert_eq!(
        events,
        vec![
            ModelEvent::Text("Hel".into()),
            ModelEvent::Text("lo".into()),
            ModelEvent::ToolCall(ToolCall {
                id: "c1".into(),
                name: "lookup".into(),
                arguments: "{\"name\":\"x\"}".into()
            }),
        ]
    );
}

fn openai_sse() -> semafore_models::SseParser {
    semafore_models::SseParser::default()
}

/// Serves one HTTP response whose SSE body is written in parts with pauses, then records the
/// request body it received.
async fn serve_once(parts: Vec<(&'static str, u64)>) -> (String, tokio::task::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 65536];
        let mut req = String::new();
        loop {
            let n = sock.read(&mut buf).await.unwrap();
            req.push_str(&String::from_utf8_lossy(&buf[..n]));
            if let Some(h) = req.find("\r\n\r\n") {
                let len: usize = req[..h]
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|v| v.trim().parse().unwrap())
                    })
                    .unwrap_or(0);
                if req.len() >= h + 4 + len {
                    break;
                }
            }
        }
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";
        if sock.write_all(head.as_bytes()).await.is_err() {
            return req;
        }
        for (part, pause) in parts {
            tokio::time::sleep(Duration::from_millis(pause)).await;
            let chunk = format!("{:x}\r\n{}\r\n", part.len(), part);
            if sock.write_all(chunk.as_bytes()).await.is_err() {
                return req;
            }
        }
        let _ = sock.write_all(b"0\r\n\r\n").await;
        req
    });
    (format!("http://{addr}/v1"), handle)
}

#[tokio::test]
async fn openai_compatible_streams_from_a_local_server() {
    let (base, server) = serve_once(vec![
        (
            "data: {\"choices\":[{\"delta\":{\"content\":\"It is \"}}]}\n\n",
            0,
        ),
        (
            "data: {\"choices\":[{\"delta\":{\"content\":\"a cup.\"}}]}\n\n",
            5,
        ),
        ("data: [DONE]\n\n", 0),
    ])
    .await;
    let model = OpenAiCompatible::new("qwen2.5-7b", base, Some("test-key".into())).unwrap();
    let mut req = user("what is this?");
    req.tools.push(ToolSpec {
        name: "lookup".into(),
        description: "find".into(),
        parameters: serde_json::json!({"type": "object"}),
    });
    let (events, result) = collect(&model, req, CancellationToken::new()).await;
    result.unwrap();
    assert_eq!(
        events,
        vec![
            ModelEvent::Text("It is ".into()),
            ModelEvent::Text("a cup.".into())
        ]
    );
    let raw = server.await.unwrap();
    assert!(raw.starts_with("POST /v1/chat/completions"));
    assert!(
        raw.to_ascii_lowercase()
            .contains("authorization: bearer test-key")
    );
    assert!(raw.contains("\"stream\":true"));
    assert!(raw.contains("\"tools\""));
}

#[tokio::test]
async fn openai_compatible_stops_on_cancel() {
    let (base, _server) = serve_once(vec![
        (
            "data: {\"choices\":[{\"delta\":{\"content\":\"one \"}}]}\n\n",
            0,
        ),
        (
            "data: {\"choices\":[{\"delta\":{\"content\":\"two\"}}]}\n\n",
            2_000,
        ),
    ])
    .await;
    let model = OpenAiCompatible::new("m", base, None).unwrap();
    let cancel = CancellationToken::new();
    let c = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        c.cancel();
    });
    let started = std::time::Instant::now();
    let (events, result) = collect(&model, user("hi"), cancel).await;
    result.unwrap();
    assert_eq!(events, vec![ModelEvent::Text("one ".into())]);
    assert!(
        started.elapsed() < Duration::from_millis(1_500),
        "cancel did not stop the stream"
    );
}

#[tokio::test]
async fn http_errors_are_reported_with_status() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = sock.read(&mut buf).await;
        let _ = sock
            .write_all(b"HTTP/1.1 401 Unauthorized\r\ncontent-length: 12\r\n\r\nbad api key!")
            .await;
    });
    let model = OpenAiCompatible::new("m", format!("http://{addr}"), None).unwrap();
    let (_, result) = collect(&model, user("hi"), CancellationToken::new()).await;
    assert!(matches!(
        result,
        Err(ModelError::Status { status: 401, .. })
    ));
}

#[tokio::test(start_paused = true)]
async fn fake_model_scripts_tool_calls_and_echoes() {
    let model = FakeModel::new(vec![
        vec![FakeStep::ToolCall {
            name: "lookup".into(),
            arguments: serde_json::json!({"q": "cup"}),
        }],
        vec![FakeStep::Text {
            text: "Found: {tool}".into(),
            delay_ms: 10,
        }],
    ]);
    let (events, _) = collect(&model, user("hi"), CancellationToken::new()).await;
    assert!(matches!(&events[0], ModelEvent::ToolCall(c) if c.name == "lookup"));
    let mut req = user("hi");
    req.messages
        .push(ChatMessage::tool_result("call_0_1", "a blue cup"));
    let (events, _) = collect(&model, req, CancellationToken::new()).await;
    assert_eq!(events, vec![ModelEvent::Text("Found: a blue cup".into())]);
    assert_eq!(model.calls(), 2);

    let echo = FakeModel::echo(5);
    let (events, _) = collect(&echo, user("hello there friend"), CancellationToken::new()).await;
    assert_eq!(events.len(), 3);
}

#[tokio::test(start_paused = true)]
async fn fake_model_honours_cancel_between_steps() {
    let model = FakeModel::echo(100);
    let cancel = CancellationToken::new();
    let c = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(250)).await;
        c.cancel();
    });
    let (events, _) = collect(&model, user("a b c d e f"), cancel).await;
    assert_eq!(events.len(), 2);
}

#[test]
fn vision_requests_carry_images_as_content_parts() {
    use semafore_models::{ChatMessage, ChatRequest, ImageInput, OpenAiCompatible, Role};
    let mut user = ChatMessage::new(Role::User, "what is this");
    user.images.push(ImageInput {
        media_type: "image/jpeg".into(),
        data: std::sync::Arc::from(vec![0xFF, 0xD8, 0xFF]),
    });
    let request = ChatRequest {
        messages: vec![ChatMessage::new(Role::System, "sys"), user],
        ..ChatRequest::default()
    };

    let vision = OpenAiCompatible::new("m", "http://x", None)
        .unwrap()
        .with_vision(true);
    assert!(semafore_models::ChatModel::capabilities(&vision).vision);
    let body = vision.request_body(&request);
    assert_eq!(body["messages"][0]["content"], "sys");
    let parts = body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(
        parts[0],
        serde_json::json!({"type": "text", "text": "what is this"})
    );
    assert_eq!(parts[1]["type"], "image_url");
    assert_eq!(parts[1]["image_url"]["url"], "data:image/jpeg;base64,/9j/");

    // Without vision the images are not sent and content stays a string.
    let plain = OpenAiCompatible::new("m", "http://x", None).unwrap();
    assert!(!semafore_models::ChatModel::capabilities(&plain).vision);
    assert_eq!(
        plain.request_body(&request)["messages"][1]["content"],
        "what is this"
    );
}

#[test]
fn native_provider_context_is_not_serialized_into_remote_requests() {
    use semafore_models::{ChatRequest, OpenAiCompatible, ProviderContext};
    let request = ChatRequest {
        context: Some(ProviderContext {
            session_id: "private-session".into(),
            generation: Some(42),
            output_id: Some("out_private".into()),
        }),
        ..user("hello")
    };
    assert!(
        !serde_json::to_string(&request)
            .unwrap()
            .contains("private-session")
    );
    let body = OpenAiCompatible::new("m", "http://local", None)
        .unwrap()
        .request_body(&request);
    assert!(body.get("context").is_none());
    assert!(!body.to_string().contains("private-session"));
}
