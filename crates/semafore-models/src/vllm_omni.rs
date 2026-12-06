//! Semafore's own vLLM-Omni engine over its duplex WebSocket (`/v1/realtime?duplex=1`).
//!
//! Contract: <https://docs.vllm.ai/projects/vllm-omni/en/v0.32.0/serving/realtime_duplex_api/>,
//! the same pin `adapters/.../sidecar.py` binds. The engine is native full duplex, but the
//! runtime keeps turn taking: the session opens with `turn_detection: null` and
//! `extra_body.auto_response: false`, so the engine only speaks when the runtime commits an
//! utterance and sends `response.create`.
//!
//! History follows playback (`playback_commit_policy: ack_only`): a reply the user cut off
//! is settled with a hard `playback.ack` (`truncate: true`) at the heard offset, and a reply
//! heard to the end is settled with a progress ack for its whole length before the next user
//! input. Audio in and out is PCM16; the rates the engine reports in `session.created` must
//! match the declared [`RealtimeFormat`] or the connection is refused.

use crate::realtime::{
    RealtimeCapabilities, RealtimeCommand, RealtimeConnection, RealtimeEvent, RealtimeFormat,
    RealtimeModel, RealtimeSetup,
};
use crate::{BoxFuture, ModelError, ToolCall};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_util::sync::CancellationToken;

/// Default user-audio rate of the MiniCPM-o duplex lane.
pub const VLLM_OMNI_INPUT_RATE: u32 = 16_000;
/// Default reply-audio rate of the MiniCPM-o duplex lane.
pub const VLLM_OMNI_OUTPUT_RATE: u32 = 24_000;
/// Revisions that name a moving target rather than a deployment.
const FLOATING: [&str; 3] = ["latest", "main", "HEAD"];
const HEARTBEAT: Duration = Duration::from_secs(20);

/// vLLM-Omni duplex provider, pinned to an immutable engine revision.
#[derive(Clone)]
pub struct VllmOmni {
    model: String,
    url: String,
    engine_revision: String,
    api_key: Option<String>,
    /// Rates the deployment serves; checked against `session.created`.
    pub format: RealtimeFormat,
    /// What the deployment's model supports. MiniCPM-o: truncate, no tool calls.
    pub caps: RealtimeCapabilities,
    /// Voice clone prompt (`data:audio/wav;base64,...`) for models that take one.
    pub ref_audio: Option<String>,
    pub idle_timeout_s: u32,
    pub connect_timeout: Duration,
}

impl std::fmt::Debug for VllmOmni {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VllmOmni")
            .field("model", &self.model)
            .field("url", &self.url)
            .field("engine_revision", &self.engine_revision)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .finish()
    }
}

impl VllmOmni {
    /// `url` is the engine's `ws(s)://host/v1/realtime`; `duplex=1` is added to its query.
    /// Refuses a missing or floating `engine_revision` and any other scheme.
    pub fn new(
        model: impl Into<String>,
        url: impl Into<String>,
        engine_revision: impl Into<String>,
        api_key: Option<String>,
    ) -> Result<Self, ModelError> {
        let engine_revision = engine_revision.into();
        if engine_revision.trim().is_empty() || FLOATING.contains(&engine_revision.as_str()) {
            return Err(ModelError::Config(
                "vLLM-Omni needs an immutable engine revision, not a branch or latest".into(),
            ));
        }
        Ok(Self {
            model: model.into(),
            url: duplex_url(&url.into())?,
            engine_revision,
            api_key,
            format: RealtimeFormat {
                input_rate: VLLM_OMNI_INPUT_RATE,
                output_rate: VLLM_OMNI_OUTPUT_RATE,
            },
            caps: RealtimeCapabilities {
                tool_calls: false,
                truncate: true,
                input_transcript: false,
                video_input: false,
            },
            ref_audio: None,
            idle_timeout_s: 120,
            connect_timeout: Duration::from_secs(30),
        })
    }

    pub fn engine_revision(&self) -> &str {
        &self.engine_revision
    }

    fn session_config(&self, setup: &RealtimeSetup) -> Value {
        let modalities: &[&str] = if setup.audio_output {
            &["audio", "text"]
        } else {
            &["text"]
        };
        let mut session = json!({
            "model": self.model,
            "modalities": modalities,
            "instructions": setup.instructions,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "turn_detection": Value::Null,
            "playback_commit_policy": "ack_only",
            "idle_timeout_s": self.idle_timeout_s,
            "extra_body": {"auto_response": false},
        });
        if let Some(voice) = &setup.voice {
            session["voice"] = json!(voice);
        }
        if let Some(reference) = &self.ref_audio {
            session["ref_audio"] = json!(reference);
        }
        if self.caps.tool_calls && !setup.tools.is_empty() {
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
            session["tools"] = json!(tools);
        }
        session
    }

    /// Fails closed when the engine negotiated something the runtime was not told about.
    fn check_session(&self, created: &Value) -> Result<(), ModelError> {
        let session = created.get("session").unwrap_or(created);
        let rate = |path: &[&str]| -> Option<u64> {
            let mut v = session;
            for p in path {
                v = v.get(p)?;
            }
            v.as_u64()
        };
        let input = rate(&["audio", "input", "sample_rate_hz"])
            .or_else(|| rate(&["audio", "input", "format", "rate"]));
        let output = rate(&["audio", "output", "format", "rate"]);
        for (side, got, want) in [
            ("input", input, self.format.input_rate),
            ("output", output, self.format.output_rate),
        ] {
            if let Some(got) = got
                && got != u64::from(want)
            {
                return Err(ModelError::Config(format!(
                    "engine {side} audio is {got} Hz but the provider declares {want} Hz"
                )));
            }
        }
        let flag = |name: &str| session.get("capabilities")?.get(name)?.as_bool();
        if flag("supports_client_commit") == Some(false) {
            return Err(ModelError::Config(
                "engine does not take client commits; the runtime gates turns".into(),
            ));
        }
        if self.caps.truncate && flag("supports_audio_truncate") == Some(false) {
            return Err(ModelError::Config(
                "engine cannot truncate audio; declare truncate = false".into(),
            ));
        }
        Ok(())
    }
}

/// Adds `duplex=1` to a `ws(s)` URL, replacing any `duplex` value already there.
fn duplex_url(url: &str) -> Result<String, ModelError> {
    if !(url.starts_with("ws://") || url.starts_with("wss://")) {
        return Err(ModelError::Config(
            "vLLM-Omni needs a ws:// or wss:// URL".into(),
        ));
    }
    let (base, query) = url.split_once('?').unwrap_or((url, ""));
    let mut params: Vec<&str> = query
        .split('&')
        .filter(|p| !p.is_empty() && *p != "duplex" && !p.starts_with("duplex="))
        .collect();
    params.push("duplex=1");
    Ok(format!("{base}?{}", params.join("&")))
}

impl RealtimeModel for VllmOmni {
    fn name(&self) -> &str {
        &self.model
    }

    fn format(&self) -> RealtimeFormat {
        self.format
    }

    fn capabilities(&self) -> RealtimeCapabilities {
        self.caps
    }

    fn connect(
        &self,
        setup: RealtimeSetup,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<RealtimeConnection, ModelError>> {
        let this = self.clone();
        Box::pin(async move {
            let mut request = this
                .url
                .as_str()
                .into_client_request()
                .map_err(|e| ModelError::Config(format!("vLLM-Omni url: {e}")))?;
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
                // The client speaks first: the first session.update creates the session.
                let update =
                    json!({"type": "session.update", "session": this.session_config(&setup)});
                socket
                    .send(Message::Text(update.to_string().into()))
                    .await
                    .map_err(|e| ModelError::Request(e.to_string()))?;
                loop {
                    match next_json(&mut socket).await? {
                        Some(e) if kind(&e) == "session.created" => {
                            this.check_session(&e)?;
                            break;
                        }
                        Some(e) if kind(&e) == "error" => {
                            return Err(ModelError::Request(error_message(&e)));
                        }
                        Some(_) => {}
                        None => return Err(ModelError::Protocol("closed before session".into())),
                    }
                }
                Ok::<_, ModelError>(socket)
            };
            let socket = tokio::time::timeout(this.connect_timeout, open)
                .await
                .map_err(|_| ModelError::Request("vLLM-Omni connection timed out".into()))??;
            let (cmd_tx, cmd_rx) = mpsc::channel(64);
            let (ev_tx, ev_rx) = mpsc::channel(256);
            let state = State::new(this.format);
            tokio::spawn(run(socket, state, cmd_rx, ev_tx, cancel));
            Ok(RealtimeConnection {
                commands: cmd_tx,
                events: ev_rx,
            })
        })
    }
}

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

fn connect_error(e: &tokio_tungstenite::tungstenite::Error) -> String {
    use tokio_tungstenite::tungstenite::Error as E;
    match e {
        E::Http(resp) => format!(
            "vLLM-Omni handshake returned HTTP {}",
            resp.status().as_u16()
        ),
        other => format!("vLLM-Omni connection failed: {other}"),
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

/// Realtime-route errors nest under `error`; handshake errors are flat.
fn error_message(e: &Value) -> String {
    str_at(e, &["error", "message"])
        .or_else(|| str_at(e, &["error"]))
        .or_else(|| str_at(e, &["message"]))
        .unwrap_or("engine error")
        .chars()
        .take(200)
        .collect()
}

fn error_event_id(e: &Value) -> Option<&str> {
    str_at(e, &["error", "event_id"]).or_else(|| str_at(e, &["event_id"]))
}

/// One requested reply: its engine response and how much audio it produced.
#[derive(Debug, Default)]
struct Reply {
    response_id: Option<String>,
    samples: u64,
    done: bool,
}

/// Connection state: maps engine responses to runtime tags and settles history.
#[derive(Debug)]
struct State {
    format: RealtimeFormat,
    /// Requested replies not yet created, with the `event_id` of their `response.create`.
    pending: VecDeque<(u64, String)>,
    by_response: HashMap<String, u64>,
    /// Replies not yet settled with a playback ack, by tag.
    replies: BTreeMap<u64, Reply>,
    cancelled: HashSet<u64>,
    next_event: u64,
}

impl State {
    fn new(format: RealtimeFormat) -> Self {
        Self {
            format,
            pending: VecDeque::new(),
            by_response: HashMap::new(),
            replies: BTreeMap::new(),
            cancelled: HashSet::new(),
            next_event: 0,
        }
    }

    fn event_id(&mut self) -> String {
        self.next_event += 1;
        format!("semafore_{}", self.next_event)
    }

    fn tag_of(&self, e: &Value) -> Option<u64> {
        let id = str_at(e, &["response_id"]).or_else(|| str_at(e, &["response", "id"]))?;
        self.by_response.get(id).copied()
    }

    fn live_tag(&self, e: &Value) -> Option<u64> {
        self.tag_of(e).filter(|t| !self.cancelled.contains(t))
    }

    fn reply_ms(&self, reply: &Reply) -> u64 {
        reply.samples * 1000 / u64::from(self.format.output_rate.max(1))
    }

    /// Finished replies the user was not cut off from were heard in full: commit them.
    fn settle_heard(&mut self) -> Vec<Value> {
        let heard: Vec<u64> = self
            .replies
            .iter()
            .filter(|(tag, r)| r.done && !self.cancelled.contains(tag))
            .map(|(tag, _)| *tag)
            .collect();
        let mut out = Vec::new();
        for tag in heard {
            if let Some(reply) = self.replies.remove(&tag)
                && let Some(id) = &reply.response_id
            {
                let ms = self.reply_ms(&reply);
                out.push(ack(id, ms, false));
            }
        }
        out
    }

    fn command(&mut self, command: RealtimeCommand) -> Vec<Value> {
        match command {
            RealtimeCommand::Instructions(text) => vec![json!({
                "type": "session.update",
                "session": {"instructions": text},
            })],
            RealtimeCommand::UserAudio(samples) => {
                if samples.is_empty() {
                    return Vec::new();
                }
                let mut out = self.settle_heard();
                let rate = self.format.input_rate;
                for chunk in samples.chunks(rate.max(1) as usize) {
                    let bytes: Vec<u8> = chunk.iter().flat_map(|s| s.to_le_bytes()).collect();
                    out.push(json!({
                        "type": "input_audio_buffer.append",
                        "audio": B64.encode(bytes),
                        "input_audio_format": "pcm16",
                        "sample_rate_hz": rate,
                        "duration_ms": chunk.len() as u64 * 1000 / u64::from(rate.max(1)),
                        "is_speech": true,
                    }));
                }
                out.push(json!({"type": "input_audio_buffer.commit", "final": true}));
                out
            }
            RealtimeCommand::UserText(text) => {
                let mut out = self.settle_heard();
                out.push(json!({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    },
                }));
                out
            }
            RealtimeCommand::Respond { tag } => {
                if self.cancelled.contains(&tag) {
                    return Vec::new();
                }
                let id = self.event_id();
                self.pending.push_back((tag, id.clone()));
                self.replies.entry(tag).or_default();
                vec![json!({"type": "response.create", "event_id": id})]
            }
            RealtimeCommand::Cancel { tag } => {
                self.cancelled.insert(tag);
                self.by_response
                    .iter()
                    .filter(|(_, t)| **t == tag)
                    .map(|(id, _)| json!({"type": "response.cancel", "response_id": id}))
                    .collect()
            }
            // Declared without video input; the runtime sends no frames.
            RealtimeCommand::Image(_) => Vec::new(),
            RealtimeCommand::Truncate { tag, played_ms } => {
                let Some(reply) = self.replies.remove(&tag) else {
                    return Vec::new();
                };
                match &reply.response_id {
                    Some(id) => vec![ack(id, played_ms.min(self.reply_ms(&reply)), true)],
                    None => Vec::new(),
                }
            }
            RealtimeCommand::ToolResult { call_id, output } => vec![json!({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": output},
            })],
        }
    }

    /// Translates one engine event. Returns runtime events and engine events to send back.
    fn event(&mut self, e: &Value) -> (Vec<RealtimeEvent>, Vec<Value>) {
        let mut back = Vec::new();
        let out = match kind(e) {
            "response.created" => {
                let id = str_at(e, &["response_id"]).or_else(|| str_at(e, &["response", "id"]));
                let Some(id) = id else {
                    return (Vec::new(), back);
                };
                match self.pending.pop_front() {
                    Some((tag, _)) => {
                        self.by_response.insert(id.to_owned(), tag);
                        self.replies.entry(tag).or_default().response_id = Some(id.to_owned());
                        if self.cancelled.contains(&tag) {
                            back.push(json!({"type": "response.cancel", "response_id": id}));
                        }
                    }
                    None => {
                        // The runtime owns turn taking: a reply nobody asked for is stopped.
                        tracing::warn!("vLLM-Omni opened a reply nobody requested; cancelled");
                        back.push(json!({"type": "response.cancel", "response_id": id}));
                    }
                }
                Vec::new()
            }
            "response.output_audio.delta" => self.audio(e),
            "response.output_audio_transcript.delta" | "response.output_text.delta" => {
                match (self.live_tag(e), str_at(e, &["delta"])) {
                    (Some(tag), Some(text)) if !text.is_empty() => vec![RealtimeEvent::Text {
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
            "response.done" => self.done(e),
            "conversation.item.input_audio_transcription.completed" => {
                match str_at(e, &["transcript"]) {
                    Some(t) if !t.trim().is_empty() => {
                        vec![RealtimeEvent::InputTranscript(t.trim().to_owned())]
                    }
                    _ => Vec::new(),
                }
            }
            "error" => {
                let failed_request = error_event_id(e).and_then(|id| {
                    let at = self.pending.iter().position(|(_, eid)| eid == id)?;
                    self.pending.remove(at)
                });
                match failed_request {
                    Some((tag, _)) => {
                        self.replies.remove(&tag);
                        vec![RealtimeEvent::Failed {
                            tag,
                            reason: error_message(e),
                        }]
                    }
                    None => {
                        tracing::warn!(error = %error_message(e), "vLLM-Omni engine error");
                        Vec::new()
                    }
                }
            }
            _ => Vec::new(),
        };
        (out, back)
    }

    fn audio(&mut self, e: &Value) -> Vec<RealtimeEvent> {
        let (Some(tag), Some(b64)) = (self.live_tag(e), str_at(e, &["delta"])) else {
            return Vec::new();
        };
        if let Some(rate) = e.get("sample_rate_hz").and_then(Value::as_u64)
            && rate != u64::from(self.format.output_rate)
        {
            tracing::warn!(rate, "vLLM-Omni audio at an undeclared rate; dropped");
            return Vec::new();
        }
        let Ok(bytes) = B64.decode(b64) else {
            tracing::warn!("vLLM-Omni audio delta was not base64; dropped");
            return Vec::new();
        };
        let samples: Vec<i16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        if let Some(reply) = self.replies.get_mut(&tag) {
            reply.samples += samples.len() as u64;
        }
        vec![RealtimeEvent::Audio { tag, samples }]
    }

    fn done(&mut self, e: &Value) -> Vec<RealtimeEvent> {
        let Some(tag) = self.tag_of(e) else {
            return Vec::new();
        };
        if let Some(id) = str_at(e, &["response_id"]).or_else(|| str_at(e, &["response", "id"])) {
            self.by_response.remove(id);
        }
        if let Some(reply) = self.replies.get_mut(&tag) {
            reply.done = true;
        }
        if self.cancelled.contains(&tag) {
            return Vec::new();
        }
        let failed = |reason: String| {
            vec![RealtimeEvent::Failed {
                tag,
                reason: reason.chars().take(200).collect(),
            }]
        };
        match str_at(e, &["response", "status"]) {
            Some("failed") => {
                self.replies.remove(&tag);
                failed(
                    str_at(e, &["response", "status_details", "error", "message"])
                        .or_else(|| str_at(e, &["response", "status_details", "reason"]))
                        .unwrap_or("engine reply failed")
                        .to_owned(),
                )
            }
            Some("cancelled") => {
                self.replies.remove(&tag);
                failed("engine cancelled the reply".into())
            }
            _ => vec![RealtimeEvent::Done { tag }],
        }
    }

    /// Replies still owed when the connection ends.
    fn owed(&self) -> Vec<u64> {
        let mut tags: Vec<u64> = self
            .pending
            .iter()
            .map(|(t, _)| *t)
            .chain(self.by_response.values().copied())
            .filter(|t| !self.cancelled.contains(t))
            .collect();
        tags.sort_unstable();
        tags.dedup();
        tags
    }
}

fn ack(response_id: &str, played_ms: u64, truncate: bool) -> Value {
    json!({
        "type": "playback.ack",
        "response_id": response_id,
        "played_ms": played_ms,
        "committed_ms": played_ms,
        "truncate": truncate,
    })
}

async fn run(
    socket: Socket,
    mut state: State,
    mut commands: mpsc::Receiver<RealtimeCommand>,
    events: mpsc::Sender<RealtimeEvent>,
    cancel: CancellationToken,
) {
    let (mut sink, mut stream) = socket.split();
    let mut heartbeat = tokio::time::interval(HEARTBEAT);
    heartbeat.tick().await;
    let mut closing = false;
    let reason = loop {
        tokio::select! {
            _ = cancel.cancelled() => { closing = true; break "session ended".to_owned() }
            _ = heartbeat.tick() => {
                let beat = json!({"type": "session.heartbeat"}).to_string();
                if let Err(e) = sink.send(Message::Text(beat.into())).await {
                    break format!("vLLM-Omni send failed: {e}");
                }
            }
            c = commands.recv() => {
                let Some(c) = c else { closing = true; break "session ended".to_owned() };
                let mut failed = None;
                for out in state.command(c) {
                    if let Err(e) = sink.send(Message::Text(out.to_string().into())).await {
                        failed = Some(format!("vLLM-Omni send failed: {e}"));
                        break;
                    }
                }
                if let Some(f) = failed { break f; }
            }
            m = stream.next() => {
                let text = match m {
                    Some(Ok(Message::Text(t))) => t,
                    Some(Ok(Message::Close(_))) | None => break "engine closed the connection".to_owned(),
                    Some(Ok(_)) => continue,
                    Some(Err(e)) => break format!("vLLM-Omni receive failed: {e}"),
                };
                let Ok(value) = serde_json::from_str::<Value>(text.as_str()) else {
                    tracing::warn!("vLLM-Omni sent invalid JSON; ignored");
                    continue;
                };
                if kind(&value) == "session.closed" {
                    break format!(
                        "engine closed the session: {}",
                        str_at(&value, &["reason"]).unwrap_or("unknown")
                    );
                }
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
    if closing {
        // Release the engine-resident session now rather than after its disconnect grace.
        let close = json!({"type": "session.close"}).to_string();
        let _ = sink.send(Message::Text(close.into())).await;
    }
    let _ = sink.close().await;
    for tag in state.owed() {
        let failed = RealtimeEvent::Failed {
            tag,
            reason: reason.clone(),
        };
        if events.send(failed).await.is_err() {
            return;
        }
    }
    let _ = events.send(RealtimeEvent::Closed { reason }).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> State {
        State::new(RealtimeFormat {
            input_rate: VLLM_OMNI_INPUT_RATE,
            output_rate: VLLM_OMNI_OUTPUT_RATE,
        })
    }

    fn reply(s: &mut State, tag: u64, id: &str, samples: usize) {
        s.command(RealtimeCommand::Respond { tag });
        s.event(&json!({"type": "response.created", "response_id": id, "response": {"status": "in_progress"}}));
        let pcm = B64.encode(vec![0u8; samples * 2]);
        s.event(&json!({"type": "response.output_audio.delta", "response_id": id, "delta": pcm, "sample_rate_hz": 24000}));
    }

    #[test]
    fn floating_revisions_and_other_schemes_are_refused() {
        for rev in ["", "latest", "main", "HEAD"] {
            assert!(VllmOmni::new("m", "ws://h/v1/realtime", rev, None).is_err());
        }
        assert!(VllmOmni::new("m", "http://h/v1/realtime", "abc123", None).is_err());
        let ok = VllmOmni::new("m", "wss://h/v1/realtime?duplex=0&x=1", "abc123", None).unwrap();
        assert_eq!(ok.url, "wss://h/v1/realtime?x=1&duplex=1");
        assert_eq!(ok.engine_revision(), "abc123");
    }

    #[test]
    fn the_session_turns_the_engines_own_turn_taking_off() {
        let mut m =
            VllmOmni::new("openbmb/MiniCPM-o-4_5", "ws://h/v1/realtime", "r1", None).unwrap();
        m.ref_audio = Some("data:audio/wav;base64,AAAA".into());
        let setup = RealtimeSetup {
            instructions: "Be brief.".into(),
            tools: vec![crate::ToolSpec {
                name: "f".into(),
                description: String::new(),
                parameters: json!({}),
            }],
            voice: None,
            audio_output: true,
        };
        let s = m.session_config(&setup);
        assert_eq!(s["turn_detection"], Value::Null);
        assert_eq!(s["extra_body"]["auto_response"], false);
        assert_eq!(s["playback_commit_policy"], "ack_only");
        assert_eq!(s["modalities"], json!(["audio", "text"]));
        assert!(s.get("tools").is_none(), "MiniCPM-o takes no tools");
        m.caps.tool_calls = true;
        assert_eq!(m.session_config(&setup)["tools"][0]["name"], "f");
    }

    #[test]
    fn negotiated_rates_and_capabilities_must_match_the_declaration() {
        let m = VllmOmni::new("m", "ws://h/v1/realtime", "r1", None).unwrap();
        let created = |input: u64, truncate: bool| {
            json!({"type": "session.created", "session": {
                "audio": {"input": {"sample_rate_hz": input}, "output": {"format": {"rate": 24000}}},
                "capabilities": {"supports_audio_truncate": truncate},
            }})
        };
        assert!(m.check_session(&created(16000, true)).is_ok());
        assert!(m.check_session(&created(24000, true)).is_err());
        assert!(m.check_session(&created(16000, false)).is_err());
        assert!(m.check_session(&json!({"type": "session.created"})).is_ok());
    }

    #[test]
    fn a_heard_reply_is_committed_in_full_before_the_next_input() {
        let mut s = state();
        reply(&mut s, 1, "r1", 12_000);
        let (ev, _) = s.event(&json!({"type": "response.done", "response_id": "r1", "response": {"status": "completed"}}));
        assert_eq!(ev, vec![RealtimeEvent::Done { tag: 1 }]);
        let out = s.command(RealtimeCommand::UserAudio(vec![1; 16_010]));
        assert_eq!(out[0], ack("r1", 500, false));
        assert_eq!(out[1]["sample_rate_hz"], 16000);
        assert_eq!(out[1]["duration_ms"], 1000);
        assert_eq!(out[2]["duration_ms"], 0);
        assert_eq!(
            out[3],
            json!({"type": "input_audio_buffer.commit", "final": true})
        );
        // Settled once only.
        assert_eq!(s.command(RealtimeCommand::UserText("x".into())).len(), 1);
    }

    #[test]
    fn a_cut_reply_is_truncated_at_what_was_heard_and_never_committed_in_full() {
        let mut s = state();
        reply(&mut s, 2, "r2", 24_000);
        assert_eq!(
            s.command(RealtimeCommand::Cancel { tag: 2 }),
            vec![json!({"type": "response.cancel", "response_id": "r2"})]
        );
        let out = s.command(RealtimeCommand::Truncate {
            tag: 2,
            played_ms: 5_000,
        });
        assert_eq!(out, vec![ack("r2", 1000, true)]);
        let (ev, _) = s.event(&json!({"type": "response.done", "response_id": "r2", "response": {"status": "cancelled"}}));
        assert!(ev.is_empty());
        assert_eq!(s.command(RealtimeCommand::UserText("x".into())).len(), 1);
    }

    #[test]
    fn unrequested_replies_are_cancelled_and_rejected_requests_fail_their_tag() {
        let mut s = state();
        let (ev, back) = s.event(&json!({"type": "response.created", "response_id": "rx"}));
        assert!(ev.is_empty());
        assert_eq!(
            back,
            vec![json!({"type": "response.cancel", "response_id": "rx"})]
        );
        s.command(RealtimeCommand::Respond { tag: 4 });
        let (ev, _) = s.event(&json!({"type": "error", "error": {"type": "invalid_request_error", "code": "response_create_without_input", "message": "no input", "event_id": "semafore_1"}}));
        assert_eq!(
            ev,
            vec![RealtimeEvent::Failed {
                tag: 4,
                reason: "no input".into()
            }]
        );
        assert!(s.owed().is_empty());
        // Audio at a rate the runtime was not told about is not passed on.
        reply(&mut s, 5, "r5", 0);
        let (ev, _) = s.event(&json!({"type": "response.output_audio.delta", "response_id": "r5", "delta": "AAAA", "sample_rate_hz": 16000}));
        assert!(ev.is_empty());
        assert_eq!(s.owed(), vec![5]);
    }
}
