//! OpenAI Realtime over WebSocket (`wss://api.openai.com/v1/realtime`), GA event shapes.
//!
//! The session runs with the provider's turn detection off (`turn_detection: null`): the
//! runtime commits each user utterance and asks for every reply itself. Audio is 24 kHz mono
//! `s16le`, base64 in JSON events. Replies are matched to runtime tags in the order they were
//! requested (the runtime asks for one reply at a time), and to provider response IDs from
//! `response.created` on.
//!
//! Camera frames are images on user messages here (`input_image`), not a stream: the newest
//! frame that arrived since the last reply is added as its own user item just before the next
//! `response.create`, so the model sees one current view per reply and its context grows by at
//! most one image per turn.

use crate::realtime::{
    RealtimeCapabilities, RealtimeCommand, RealtimeConnection, RealtimeEvent, RealtimeFormat,
    RealtimeModel, RealtimeSetup,
};
use crate::{BoxFuture, ImageInput, ModelError, ToolCall};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_util::sync::CancellationToken;

/// The only PCM rate the Realtime API accepts and produces.
pub const OPENAI_REALTIME_RATE: u32 = 24_000;
/// Samples per `input_audio_buffer.append` (one second).
const APPEND_SAMPLES: usize = OPENAI_REALTIME_RATE as usize;

/// OpenAI Realtime provider.
#[derive(Clone)]
pub struct OpenAiRealtime {
    model: String,
    url: String,
    api_key: Option<String>,
    /// Model that transcribes user audio; `None` turns transcripts off.
    pub transcribe_model: Option<String>,
    /// Shows camera frames as `input_image` (`gpt-realtime` and later). Off by default.
    pub vision: bool,
    pub connect_timeout: Duration,
}

impl std::fmt::Debug for OpenAiRealtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiRealtime")
            .field("model", &self.model)
            .field("url", &self.url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .finish()
    }
}

impl OpenAiRealtime {
    /// `url` is the WebSocket endpoint without query (`wss://api.openai.com/v1/realtime`).
    pub fn new(model: impl Into<String>, url: impl Into<String>, api_key: Option<String>) -> Self {
        Self {
            model: model.into(),
            url: url.into(),
            api_key,
            transcribe_model: Some("gpt-4o-mini-transcribe".into()),
            vision: false,
            connect_timeout: Duration::from_secs(10),
        }
    }

    /// Declares image input, so the runtime sends camera frames.
    #[must_use]
    pub fn with_vision(mut self, vision: bool) -> Self {
        self.vision = vision;
        self
    }

    fn session_config(&self, setup: &RealtimeSetup) -> Value {
        let pcm = json!({"type": "audio/pcm", "rate": OPENAI_REALTIME_RATE});
        let transcription = self
            .transcribe_model
            .as_ref()
            .map_or(Value::Null, |m| json!({"model": m}));
        let mut output = json!({"format": pcm});
        if let Some(voice) = &setup.voice {
            output["voice"] = json!(voice);
        }
        let tools: Vec<Value> = setup
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                })
            })
            .collect();
        json!({
            "type": "realtime",
            "instructions": setup.instructions,
            "output_modalities": [if setup.audio_output { "audio" } else { "text" }],
            "tools": tools,
            "audio": {
                "input": {
                    "format": pcm,
                    "turn_detection": Value::Null,
                    "transcription": transcription,
                },
                "output": output,
            },
        })
    }
}

impl RealtimeModel for OpenAiRealtime {
    fn name(&self) -> &str {
        &self.model
    }

    fn format(&self) -> RealtimeFormat {
        RealtimeFormat {
            input_rate: OPENAI_REALTIME_RATE,
            output_rate: OPENAI_REALTIME_RATE,
        }
    }

    fn capabilities(&self) -> RealtimeCapabilities {
        RealtimeCapabilities {
            tool_calls: true,
            truncate: true,
            input_transcript: self.transcribe_model.is_some(),
            video_input: self.vision,
        }
    }

    fn connect(
        &self,
        setup: RealtimeSetup,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<RealtimeConnection, ModelError>> {
        let this = self.clone();
        Box::pin(async move {
            let url = format!("{}?model={}", this.url, this.model);
            let mut request = url
                .as_str()
                .into_client_request()
                .map_err(|e| ModelError::Config(format!("realtime url: {e}")))?;
            if let Some(key) = &this.api_key {
                let value = format!("Bearer {key}")
                    .parse()
                    .map_err(|_| ModelError::Config("api key is not a valid header".into()))?;
                request.headers_mut().insert("Authorization", value);
            }
            let open = async {
                let (mut socket, _) = tokio_tungstenite::connect_async(request)
                    .await
                    .map_err(|e| ModelError::Request(connect_error(&e)))?;
                // The server speaks first.
                loop {
                    match next_json(&mut socket).await? {
                        Some(e) if kind(&e) == "session.created" => break,
                        Some(e) if kind(&e) == "error" => {
                            return Err(ModelError::Request(error_message(&e)));
                        }
                        Some(_) => {}
                        None => return Err(ModelError::Protocol("closed before session".into())),
                    }
                }
                let update =
                    json!({"type": "session.update", "session": this.session_config(&setup)});
                socket
                    .send(Message::Text(update.to_string().into()))
                    .await
                    .map_err(|e| ModelError::Request(e.to_string()))?;
                Ok::<_, ModelError>(socket)
            };
            let socket = tokio::time::timeout(this.connect_timeout, open)
                .await
                .map_err(|_| ModelError::Request("realtime connection timed out".into()))??;
            let (cmd_tx, cmd_rx) = mpsc::channel(64);
            let (ev_tx, ev_rx) = mpsc::channel(256);
            tokio::spawn(run(socket, cmd_rx, ev_tx, cancel));
            Ok(RealtimeConnection {
                commands: cmd_tx,
                events: ev_rx,
            })
        })
    }
}

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// Never echo a URL (it may carry credentials in other deployments), only the failure kind.
fn connect_error(e: &tokio_tungstenite::tungstenite::Error) -> String {
    use tokio_tungstenite::tungstenite::Error as E;
    match e {
        E::Http(resp) => format!(
            "realtime handshake returned HTTP {}",
            resp.status().as_u16()
        ),
        other => format!("realtime connection failed: {other}"),
    }
}

async fn next_json(socket: &mut Socket) -> Result<Option<Value>, ModelError> {
    while let Some(msg) = socket.next().await {
        match msg.map_err(|e| ModelError::Request(e.to_string()))? {
            Message::Text(t) => {
                let v: Value = serde_json::from_str(t.as_str())
                    .map_err(|e| ModelError::Protocol(format!("invalid event: {e}")))?;
                return Ok(Some(v));
            }
            Message::Close(_) => return Ok(None),
            _ => {}
        }
    }
    Ok(None)
}

fn kind(e: &Value) -> &str {
    e.get("type").and_then(Value::as_str).unwrap_or("")
}

fn str_at<'a>(e: &'a Value, path: &[&str]) -> Option<&'a str> {
    let mut v = e;
    for p in path {
        v = v.get(p)?;
    }
    v.as_str()
}

fn error_message(e: &Value) -> String {
    str_at(e, &["error", "message"])
        .unwrap_or("provider error")
        .chars()
        .take(200)
        .collect()
}

/// One reply's assistant audio items, in order, with their audio length in samples.
#[derive(Default)]
struct Reply {
    items: Vec<(String, u64)>,
}

/// Connection state: maps provider responses to runtime tags.
#[derive(Default)]
struct State {
    /// Requested replies not yet created, with the `event_id` of their `response.create`.
    pending: VecDeque<(u64, String)>,
    by_response: HashMap<String, u64>,
    replies: HashMap<u64, Reply>,
    cancelled: HashSet<u64>,
    next_event: u64,
    /// The newest camera frame not yet shown to the model.
    image: Option<ImageInput>,
}

impl State {
    fn event_id(&mut self) -> String {
        self.next_event += 1;
        format!("semafore_{}", self.next_event)
    }

    fn tag_of(&self, e: &Value) -> Option<u64> {
        let id = str_at(e, &["response_id"]).or_else(|| str_at(e, &["response", "id"]))?;
        self.by_response.get(id).copied()
    }

    /// Translates one runtime command into provider events.
    fn command(&mut self, command: RealtimeCommand) -> Vec<Value> {
        match command {
            RealtimeCommand::Instructions(text) => vec![json!({
                "type": "session.update",
                "session": {"type": "realtime", "instructions": text},
            })],
            RealtimeCommand::UserAudio(samples) => {
                if samples.is_empty() {
                    return Vec::new();
                }
                let mut out: Vec<Value> = samples
                    .chunks(APPEND_SAMPLES)
                    .map(|c| {
                        let bytes: Vec<u8> = c.iter().flat_map(|s| s.to_le_bytes()).collect();
                        json!({"type": "input_audio_buffer.append", "audio": B64.encode(bytes)})
                    })
                    .collect();
                out.push(json!({"type": "input_audio_buffer.commit"}));
                out
            }
            RealtimeCommand::UserText(text) => vec![json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            })],
            RealtimeCommand::Image(image) => {
                self.image = Some(image);
                Vec::new()
            }
            RealtimeCommand::Respond { tag } => {
                if self.cancelled.contains(&tag) {
                    return Vec::new();
                }
                let mut out = Vec::new();
                if let Some(image) = self.image.take() {
                    out.push(json!({
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_image", "image_url": image.data_url()}],
                        },
                    }));
                }
                let id = self.event_id();
                self.pending.push_back((tag, id.clone()));
                out.push(json!({"type": "response.create", "event_id": id}));
                out
            }
            RealtimeCommand::Cancel { tag } => {
                self.cancelled.insert(tag);
                let live: Vec<String> = self
                    .by_response
                    .iter()
                    .filter(|(_, t)| **t == tag)
                    .map(|(id, _)| id.clone())
                    .collect();
                live.into_iter()
                    .map(|id| json!({"type": "response.cancel", "response_id": id}))
                    .collect()
            }
            RealtimeCommand::Truncate { tag, played_ms } => {
                let Some(reply) = self.replies.get(&tag) else {
                    return Vec::new();
                };
                let mut left = played_ms;
                let mut out = Vec::new();
                for (item_id, samples) in &reply.items {
                    let item_ms = samples * 1000 / u64::from(OPENAI_REALTIME_RATE);
                    let cut = left.min(item_ms);
                    left -= cut;
                    if cut < item_ms {
                        out.push(json!({
                            "type": "conversation.item.truncate",
                            "item_id": item_id,
                            "content_index": 0,
                            "audio_end_ms": cut,
                        }));
                    }
                }
                out
            }
            RealtimeCommand::ToolResult { call_id, output } => vec![json!({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": output},
            })],
        }
    }

    /// Translates one provider event. Returns runtime events and provider events to send back.
    fn event(&mut self, e: &Value) -> (Vec<RealtimeEvent>, Vec<Value>) {
        let mut back = Vec::new();
        let out = match kind(e) {
            "response.created" => {
                let Some((tag, _)) = self.pending.pop_front() else {
                    return (Vec::new(), back);
                };
                if let Some(id) = str_at(e, &["response", "id"]) {
                    self.by_response.insert(id.to_owned(), tag);
                    if self.cancelled.contains(&tag) {
                        back.push(json!({"type": "response.cancel", "response_id": id}));
                    }
                }
                Vec::new()
            }
            "response.output_item.added" => {
                if let Some(tag) = self.tag_of(e)
                    && str_at(e, &["item", "type"]) == Some("message")
                    && let Some(id) = str_at(e, &["item", "id"])
                {
                    self.replies
                        .entry(tag)
                        .or_default()
                        .items
                        .push((id.to_owned(), 0));
                }
                Vec::new()
            }
            "response.output_audio.delta" => match (self.live_tag(e), str_at(e, &["delta"])) {
                (Some(tag), Some(b64)) => match B64.decode(b64) {
                    Ok(bytes) => {
                        let samples: Vec<i16> = bytes
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| i16::from_le_bytes([b[0], b[1]]))
                            .collect();
                        let item = str_at(e, &["item_id"]);
                        if let Some(reply) = self.replies.get_mut(&tag)
                            && let Some(entry) = reply
                                .items
                                .iter_mut()
                                .rev()
                                .find(|(id, _)| Some(id.as_str()) == item)
                        {
                            entry.1 += samples.len() as u64;
                        }
                        vec![RealtimeEvent::Audio { tag, samples }]
                    }
                    Err(_) => {
                        tracing::warn!("realtime audio delta was not base64; dropped");
                        Vec::new()
                    }
                },
                _ => Vec::new(),
            },
            "response.output_audio_transcript.delta" | "response.output_text.delta" => {
                match (self.live_tag(e), str_at(e, &["delta"])) {
                    (Some(tag), Some(text)) => vec![RealtimeEvent::Text {
                        tag,
                        text: text.to_owned(),
                    }],
                    _ => Vec::new(),
                }
            }
            "response.function_call_arguments.done" => match self.live_tag(e) {
                Some(tag) => vec![RealtimeEvent::ToolCall {
                    tag,
                    call: ToolCall {
                        id: str_at(e, &["call_id"]).unwrap_or_default().to_owned(),
                        name: str_at(e, &["name"]).unwrap_or_default().to_owned(),
                        arguments: str_at(e, &["arguments"]).unwrap_or("{}").to_owned(),
                    },
                }],
                None => Vec::new(),
            },
            "response.done" => {
                let Some(tag) = self.tag_of(e) else {
                    return (Vec::new(), back);
                };
                if let Some(id) = str_at(e, &["response", "id"]) {
                    self.by_response.remove(id);
                }
                if self.cancelled.contains(&tag) {
                    return (Vec::new(), back);
                }
                match str_at(e, &["response", "status"]) {
                    Some("failed") => vec![RealtimeEvent::Failed {
                        tag,
                        reason: str_at(e, &["response", "status_details", "error", "message"])
                            .unwrap_or("provider reply failed")
                            .chars()
                            .take(200)
                            .collect(),
                    }],
                    Some("cancelled") => vec![RealtimeEvent::Failed {
                        tag,
                        reason: "provider cancelled the reply".into(),
                    }],
                    _ => vec![RealtimeEvent::Done { tag }],
                }
            }
            "conversation.item.input_audio_transcription.completed" => {
                match str_at(e, &["transcript"]) {
                    Some(t) if !t.trim().is_empty() => {
                        vec![RealtimeEvent::InputTranscript(t.trim().to_owned())]
                    }
                    _ => Vec::new(),
                }
            }
            "error" => {
                let failed_request = str_at(e, &["error", "event_id"]).and_then(|id| {
                    let at = self.pending.iter().position(|(_, eid)| eid == id)?;
                    self.pending.remove(at)
                });
                match failed_request {
                    Some((tag, _)) => vec![RealtimeEvent::Failed {
                        tag,
                        reason: error_message(e),
                    }],
                    None => {
                        tracing::warn!(error = %error_message(e), "realtime provider error");
                        Vec::new()
                    }
                }
            }
            _ => Vec::new(),
        };
        (out, back)
    }

    /// The tag of an event's reply, unless that reply was cancelled.
    fn live_tag(&self, e: &Value) -> Option<u64> {
        self.tag_of(e).filter(|t| !self.cancelled.contains(t))
    }
}

async fn run(
    socket: Socket,
    mut commands: mpsc::Receiver<RealtimeCommand>,
    events: mpsc::Sender<RealtimeEvent>,
    cancel: CancellationToken,
) {
    let (mut sink, mut stream) = socket.split();
    let mut state = State::default();
    let reason = loop {
        tokio::select! {
            _ = cancel.cancelled() => break "session ended".to_owned(),
            c = commands.recv() => {
                let Some(c) = c else { break "session ended".to_owned() };
                let mut failed = None;
                for out in state.command(c) {
                    if let Err(e) = sink.send(Message::Text(out.to_string().into())).await {
                        failed = Some(format!("realtime send failed: {e}"));
                        break;
                    }
                }
                if let Some(f) = failed { break f; }
            }
            m = stream.next() => {
                let text = match m {
                    Some(Ok(Message::Text(t))) => t,
                    Some(Ok(Message::Close(_))) | None => break "provider closed the connection".to_owned(),
                    Some(Ok(_)) => continue,
                    Some(Err(e)) => break format!("realtime receive failed: {e}"),
                };
                let Ok(value) = serde_json::from_str::<Value>(text.as_str()) else {
                    tracing::warn!("realtime provider sent invalid JSON; ignored");
                    continue;
                };
                let (out, back) = state.event(&value);
                for b in back {
                    let _ = sink.send(Message::Text(b.to_string().into())).await;
                }
                for ev in out {
                    if events.send(ev).await.is_err() {
                        return;
                    }
                }
            }
        }
    };
    let _ = sink.close().await;
    let _ = events.send(RealtimeEvent::Closed { reason }).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn created(state: &mut State, id: &str) {
        state.event(&json!({"type": "response.created", "response": {"id": id}}));
    }

    #[test]
    fn the_newest_frame_is_one_image_item_before_the_next_reply() {
        let mut s = State::default();
        let frame = |b: u8| crate::ImageInput {
            media_type: "image/jpeg".into(),
            data: vec![0xFF, 0xD8, b].into(),
        };
        assert!(s.command(RealtimeCommand::Image(frame(1))).is_empty());
        assert!(s.command(RealtimeCommand::Image(frame(2))).is_empty());
        let out = s.command(RealtimeCommand::Respond { tag: 1 });
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["type"], "conversation.item.create");
        assert_eq!(
            out[0]["item"]["content"],
            json!([{"type": "input_image", "image_url": "data:image/jpeg;base64,/9gC"}])
        );
        assert_eq!(out[1]["type"], "response.create");
        // No newer frame: the next reply shows nothing again.
        let out = s.command(RealtimeCommand::Respond { tag: 2 });
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["type"], "response.create");
        assert!(
            !OpenAiRealtime::new("m", "u", None)
                .capabilities()
                .video_input
        );
        assert!(
            OpenAiRealtime::new("m", "u", None)
                .with_vision(true)
                .capabilities()
                .video_input
        );
    }

    #[test]
    fn replies_map_to_tags_in_request_order_and_cancelled_ones_are_dropped() {
        let mut s = State::default();
        s.command(RealtimeCommand::Respond { tag: 3 });
        created(&mut s, "r1");
        let (ev, _) = s.event(&json!({"type": "response.output_audio_transcript.delta", "response_id": "r1", "delta": "hi"}));
        assert_eq!(
            ev,
            vec![RealtimeEvent::Text {
                tag: 3,
                text: "hi".into()
            }]
        );
        let cancel = s.command(RealtimeCommand::Cancel { tag: 3 });
        assert_eq!(
            cancel,
            vec![json!({"type": "response.cancel", "response_id": "r1"})]
        );
        let (ev, _) = s.event(
            &json!({"type": "response.output_text.delta", "response_id": "r1", "delta": "x"}),
        );
        assert!(ev.is_empty());
        let (ev, _) = s.event(
            &json!({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}}),
        );
        assert!(ev.is_empty());
        // A reply cancelled before the provider created it is cancelled on creation.
        s.command(RealtimeCommand::Respond { tag: 4 });
        s.command(RealtimeCommand::Cancel { tag: 4 });
        let (_, back) = s.event(&json!({"type": "response.created", "response": {"id": "r2"}}));
        assert_eq!(
            back,
            vec![json!({"type": "response.cancel", "response_id": "r2"})]
        );
    }

    #[test]
    fn truncate_cuts_the_item_being_played_and_empties_later_ones() {
        let mut s = State::default();
        s.command(RealtimeCommand::Respond { tag: 1 });
        created(&mut s, "r1");
        for item in ["a", "b"] {
            s.event(&json!({"type": "response.output_item.added", "response_id": "r1", "item": {"id": item, "type": "message"}}));
            let one_second = B64.encode(vec![0u8; 48_000]);
            s.event(&json!({"type": "response.output_audio.delta", "response_id": "r1", "item_id": item, "delta": one_second}));
        }
        let out = s.command(RealtimeCommand::Truncate {
            tag: 1,
            played_ms: 1250,
        });
        assert_eq!(
            out,
            vec![
                json!({"type": "conversation.item.truncate", "item_id": "b", "content_index": 0, "audio_end_ms": 250})
            ]
        );
        let out = s.command(RealtimeCommand::Truncate {
            tag: 1,
            played_ms: 400,
        });
        assert_eq!(out.len(), 2);
        assert_eq!(out[1]["audio_end_ms"], 0);
    }

    #[test]
    fn user_audio_is_appended_in_pieces_then_committed() {
        let mut s = State::default();
        let out = s.command(RealtimeCommand::UserAudio(vec![1; APPEND_SAMPLES + 10]));
        assert_eq!(out.len(), 3);
        assert_eq!(out[2], json!({"type": "input_audio_buffer.commit"}));
        let bytes = B64.decode(out[1]["audio"].as_str().unwrap()).unwrap();
        assert_eq!(bytes.len(), 20);
        assert!(s.command(RealtimeCommand::UserAudio(Vec::new())).is_empty());
    }

    #[test]
    fn a_rejected_request_fails_its_tag_and_other_errors_do_not() {
        let mut s = State::default();
        s.command(RealtimeCommand::Respond { tag: 9 });
        let (ev, _) =
            s.event(&json!({"type": "error", "error": {"message": "nope", "event_id": "other"}}));
        assert!(ev.is_empty());
        let (ev, _) = s.event(&json!({"type": "error", "error": {"message": "bad request", "event_id": "semafore_1"}}));
        assert_eq!(
            ev,
            vec![RealtimeEvent::Failed {
                tag: 9,
                reason: "bad request".into()
            }]
        );
        assert!(s.pending.is_empty());
    }

    #[test]
    fn failed_and_tool_replies() {
        let mut s = State::default();
        s.command(RealtimeCommand::Respond { tag: 2 });
        created(&mut s, "r");
        let (ev, _) = s.event(&json!({"type": "response.function_call_arguments.done", "response_id": "r", "call_id": "c1", "name": "f", "arguments": "{\"a\":1}"}));
        assert_eq!(
            ev,
            vec![RealtimeEvent::ToolCall {
                tag: 2,
                call: ToolCall {
                    id: "c1".into(),
                    name: "f".into(),
                    arguments: "{\"a\":1}".into()
                }
            }]
        );
        let (ev, _) = s.event(
            &json!({"type": "response.done", "response": {"id": "r", "status": "completed"}}),
        );
        assert_eq!(ev, vec![RealtimeEvent::Done { tag: 2 }]);
        s.command(RealtimeCommand::Respond { tag: 2 });
        created(&mut s, "r2");
        let (ev, _) = s.event(&json!({"type": "response.done", "response": {"id": "r2", "status": "failed", "status_details": {"error": {"message": "quota"}}}}));
        assert_eq!(
            ev,
            vec![RealtimeEvent::Failed {
                tag: 2,
                reason: "quota".into()
            }]
        );
    }
}
