//! Gemini Live over WebSocket (`BidiGenerateContent`, Gemini Developer API).
//!
//! The session runs with the provider's activity detection off
//! (`realtimeInputConfig.automaticActivityDetection.disabled`): the runtime marks each user
//! utterance with `activityStart` / `activityEnd`. Gemini has no message that asks for a reply,
//! so a reply starts when the user input it answers ends: `Respond` sends the queued utterance
//! (or the queued typed turn with `turnComplete: true`). After a tool call the same model turn
//! continues once `toolResponse` arrives, so the following `Respond` of that tag sends nothing.
//!
//! Gemini has no cancel and no truncate message. `Cancel` drops the reply's remaining events
//! here and opens a user activity, which interrupts generation by default
//! (`START_OF_ACTIVITY_INTERRUPTS`); the next utterance continues that activity. The model's
//! own record of an interrupted reply is not cut to what was heard (`truncate: false`).
//!
//! Camera frames stream as `realtimeInput.video` as soon as the runtime accepts them (about one
//! per second, the rate Gemini samples video at), between and during utterances.
//!
//! Instruction changes are sent as a user turn with `turnComplete: false`, which the API
//! documents for adding context without starting a reply.

use crate::realtime::{
    RealtimeCapabilities, RealtimeCommand, RealtimeConnection, RealtimeEvent, RealtimeFormat,
    RealtimeModel, RealtimeSetup,
};
use crate::{BoxFuture, ModelError, ToolCall};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_util::sync::CancellationToken;

/// The Gemini Developer API Live endpoint.
pub const GEMINI_LIVE_URL: &str = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";
/// Gemini Live hears 16 kHz and speaks 24 kHz mono PCM16.
pub const GEMINI_INPUT_RATE: u32 = 16_000;
pub const GEMINI_OUTPUT_RATE: u32 = 24_000;
/// Samples per `realtimeInput.audio` message (100 ms).
const AUDIO_PIECE: usize = GEMINI_INPUT_RATE as usize / 10;

/// Gemini Live provider.
#[derive(Clone)]
pub struct GeminiLive {
    model: String,
    url: String,
    api_key: Option<String>,
    /// Report user and model transcripts (`inputAudioTranscription`, `outputAudioTranscription`).
    pub transcripts: bool,
    pub connect_timeout: Duration,
}

impl std::fmt::Debug for GeminiLive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiLive")
            .field("model", &self.model)
            .field("url", &self.url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .finish()
    }
}

impl GeminiLive {
    /// `model` with or without the `models/` prefix. The key travels in `x-goog-api-key`,
    /// never in the URL.
    pub fn new(model: impl Into<String>, url: impl Into<String>, api_key: Option<String>) -> Self {
        let model = model.into();
        let model = if model.starts_with("models/") {
            model
        } else {
            format!("models/{model}")
        };
        Self {
            model,
            url: url.into(),
            api_key,
            transcripts: true,
            connect_timeout: Duration::from_secs(10),
        }
    }

    fn setup_message(&self, setup: &RealtimeSetup) -> Value {
        let mut generation = json!({
            "responseModalities": [if setup.audio_output { "AUDIO" } else { "TEXT" }],
        });
        if let Some(voice) = &setup.voice {
            generation["speechConfig"] =
                json!({"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}});
        }
        let mut body = json!({
            "model": self.model,
            "generationConfig": generation,
            "realtimeInputConfig": {
                "automaticActivityDetection": {"disabled": true},
                "activityHandling": "START_OF_ACTIVITY_INTERRUPTS",
            },
        });
        if !setup.instructions.is_empty() {
            body["systemInstruction"] = json!({"parts": [{"text": setup.instructions}]});
        }
        if !setup.tools.is_empty() {
            let declarations: Vec<Value> = setup
                .tools
                .iter()
                .map(|t| {
                    json!({"name": t.name, "description": t.description, "parameters": t.parameters})
                })
                .collect();
            body["tools"] = json!([{"functionDeclarations": declarations}]);
        }
        if self.transcripts {
            body["inputAudioTranscription"] = json!({});
            if setup.audio_output {
                body["outputAudioTranscription"] = json!({});
            }
        }
        json!({"setup": body})
    }
}

impl RealtimeModel for GeminiLive {
    fn name(&self) -> &str {
        self.model.trim_start_matches("models/")
    }

    fn format(&self) -> RealtimeFormat {
        RealtimeFormat {
            input_rate: GEMINI_INPUT_RATE,
            output_rate: GEMINI_OUTPUT_RATE,
        }
    }

    fn capabilities(&self) -> RealtimeCapabilities {
        RealtimeCapabilities {
            tool_calls: true,
            truncate: false,
            input_transcript: self.transcripts,
            video_input: true,
        }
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
                .map_err(|e| ModelError::Config(format!("live url: {e}")))?;
            if let Some(key) = &this.api_key {
                let value = key
                    .parse()
                    .map_err(|_| ModelError::Config("api key is not a valid header".into()))?;
                request.headers_mut().insert("x-goog-api-key", value);
            }
            let open = async {
                let (mut socket, _) = tokio_tungstenite::connect_async(request)
                    .await
                    .map_err(|e| ModelError::Request(connect_error(&e)))?;
                let hello = this.setup_message(&setup).to_string();
                socket
                    .send(Message::Text(hello.into()))
                    .await
                    .map_err(|e| ModelError::Request(e.to_string()))?;
                loop {
                    match next_json(&mut socket).await? {
                        Some(e) if e.get("setupComplete").is_some() => break,
                        Some(_) => {}
                        None => {
                            return Err(ModelError::Protocol(
                                "live connection closed during setup".into(),
                            ));
                        }
                    }
                }
                Ok::<_, ModelError>(socket)
            };
            let socket = tokio::time::timeout(this.connect_timeout, open)
                .await
                .map_err(|_| ModelError::Request("live connection timed out".into()))??;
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

fn connect_error(e: &tokio_tungstenite::tungstenite::Error) -> String {
    use tokio_tungstenite::tungstenite::Error as E;
    match e {
        E::Http(resp) => format!("live handshake returned HTTP {}", resp.status().as_u16()),
        other => format!("live connection failed: {other}"),
    }
}

/// Server messages may come as text or binary frames; both hold one JSON object.
fn decode(msg: Message) -> Option<Result<Value, ModelError>> {
    let bytes: Vec<u8> = match msg {
        Message::Text(t) => t.as_bytes().to_vec(),
        Message::Binary(b) => b.to_vec(),
        _ => return None,
    };
    Some(
        serde_json::from_slice(&bytes)
            .map_err(|e| ModelError::Protocol(format!("invalid live message: {e}"))),
    )
}

async fn next_json(socket: &mut Socket) -> Result<Option<Value>, ModelError> {
    while let Some(msg) = socket.next().await {
        let msg = msg.map_err(|e| ModelError::Request(e.to_string()))?;
        if let Message::Close(frame) = &msg {
            let reason = frame
                .as_ref()
                .map(|f| f.reason.to_string())
                .unwrap_or_default();
            return Err(ModelError::Request(format!(
                "live connection closed: {}",
                reason.chars().take(200).collect::<String>()
            )));
        }
        if let Some(v) = decode(msg) {
            return v.map(Some);
        }
    }
    Ok(None)
}

/// Connection state: which runtime tag the model's current turn belongs to.
#[derive(Default)]
struct State {
    /// User input waiting for the `Respond` that sends it.
    audio: Vec<i16>,
    text: Vec<String>,
    /// Model turns requested and not yet complete, oldest first; content belongs to the front.
    turns: VecDeque<u64>,
    cancelled: HashSet<u64>,
    /// The front turn stopped for tool calls and continues after their responses.
    awaiting_tools: bool,
    /// A user activity is open (opened by `Cancel` to interrupt the model).
    activity_open: bool,
}

impl State {
    fn front(&self) -> Option<u64> {
        self.turns.front().copied()
    }

    fn live_front(&self) -> Option<u64> {
        self.front().filter(|t| !self.cancelled.contains(t))
    }

    fn command(&mut self, command: RealtimeCommand) -> Vec<Value> {
        match command {
            RealtimeCommand::Instructions(text) => vec![json!({
                "clientContent": {
                    "turns": [{"role": "user", "parts": [{"text": format!("Updated instructions and context:\n{text}")}]}],
                    "turnComplete": false,
                },
            })],
            RealtimeCommand::UserAudio(samples) => {
                self.audio.extend(samples);
                Vec::new()
            }
            RealtimeCommand::UserText(text) => {
                self.text.push(text);
                Vec::new()
            }
            RealtimeCommand::Image(image) => vec![json!({"realtimeInput": {"video": {
                "data": B64.encode(&*image.data),
                "mimeType": image.media_type,
            }}})],
            RealtimeCommand::Respond { tag } => self.respond(tag),
            RealtimeCommand::Cancel { tag } => {
                self.cancelled.insert(tag);
                // Interrupt only a turn that may still be generating.
                if self.turns.contains(&tag) && !self.activity_open {
                    self.activity_open = true;
                    return vec![json!({"realtimeInput": {"activityStart": {}}})];
                }
                Vec::new()
            }
            RealtimeCommand::Truncate { .. } => Vec::new(),
            RealtimeCommand::ToolResult { call_id, output } => {
                // Gemini wants an object; plain strings become {"result": ...}.
                let response = match serde_json::from_str::<Value>(&output) {
                    Ok(v @ Value::Object(_)) => v,
                    Ok(other) => json!({"result": other}),
                    Err(_) => json!({"result": output}),
                };
                vec![json!({
                    "toolResponse": {"functionResponses": [{"id": call_id, "response": response}]},
                })]
            }
        }
    }

    fn respond(&mut self, tag: u64) -> Vec<Value> {
        if self.cancelled.contains(&tag) {
            return Vec::new();
        }
        // A tool continuation: the turn resumes once the tool responses arrive.
        if self.awaiting_tools && self.front() == Some(tag) {
            self.awaiting_tools = false;
            return Vec::new();
        }
        let mut out = Vec::new();
        let audio = std::mem::take(&mut self.audio);
        let text = std::mem::take(&mut self.text);
        if !audio.is_empty() {
            if !std::mem::take(&mut self.activity_open) {
                out.push(json!({"realtimeInput": {"activityStart": {}}}));
            }
            for piece in audio.chunks(AUDIO_PIECE) {
                let bytes: Vec<u8> = piece.iter().flat_map(|s| s.to_le_bytes()).collect();
                out.push(json!({"realtimeInput": {"audio": {
                    "data": B64.encode(bytes),
                    "mimeType": format!("audio/pcm;rate={GEMINI_INPUT_RATE}"),
                }}}));
            }
            out.push(json!({"realtimeInput": {"activityEnd": {}}}));
        }
        if !text.is_empty() || out.is_empty() {
            if std::mem::take(&mut self.activity_open) {
                out.push(json!({"realtimeInput": {"activityEnd": {}}}));
            }
            let parts: Vec<Value> = text.iter().map(|t| json!({"text": t})).collect();
            let parts = if parts.is_empty() {
                vec![json!({"text": ""})]
            } else {
                parts
            };
            out.push(json!({"clientContent": {
                "turns": [{"role": "user", "parts": parts}],
                "turnComplete": true,
            }}));
        }
        self.turns.push_back(tag);
        out
    }

    fn event(&mut self, e: &Value) -> Vec<RealtimeEvent> {
        let mut out = Vec::new();
        if let Some(calls) = e
            .pointer("/toolCall/functionCalls")
            .and_then(Value::as_array)
        {
            if let Some(tag) = self.live_front() {
                for c in calls {
                    let s = |k: &str| c.get(k).and_then(Value::as_str).unwrap_or_default();
                    let args = c.get("args").cloned().unwrap_or_else(|| json!({}));
                    out.push(RealtimeEvent::ToolCall {
                        tag,
                        call: ToolCall {
                            id: s("id").to_owned(),
                            name: s("name").to_owned(),
                            arguments: args.to_string(),
                        },
                    });
                }
                out.push(RealtimeEvent::Done { tag });
                self.awaiting_tools = true;
            }
            return out;
        }
        if let Some(content) = e.get("serverContent") {
            if let Some(t) = content
                .pointer("/inputTranscription/text")
                .and_then(Value::as_str)
                .filter(|t| !t.trim().is_empty())
            {
                out.push(RealtimeEvent::InputTranscript(t.trim().to_owned()));
            }
            let tag = self.live_front();
            if let (Some(tag), Some(parts)) = (
                tag,
                content
                    .pointer("/modelTurn/parts")
                    .and_then(Value::as_array),
            ) {
                for part in parts {
                    if let Some(data) = part.pointer("/inlineData/data").and_then(Value::as_str) {
                        match B64.decode(data) {
                            Ok(bytes) => out.push(RealtimeEvent::Audio {
                                tag,
                                samples: bytes
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .map(|b| i16::from_le_bytes([b[0], b[1]]))
                                    .collect(),
                            }),
                            Err(_) => tracing::warn!("live audio was not base64; dropped"),
                        }
                    } else if let Some(text) = part.get("text").and_then(Value::as_str)
                        && part.get("thought").and_then(Value::as_bool) != Some(true)
                    {
                        out.push(RealtimeEvent::Text {
                            tag,
                            text: text.to_owned(),
                        });
                    }
                }
            }
            if let (Some(tag), Some(t)) = (
                tag,
                content
                    .pointer("/outputTranscription/text")
                    .and_then(Value::as_str),
            ) {
                out.push(RealtimeEvent::Text {
                    tag,
                    text: t.to_owned(),
                });
            }
            if content.get("turnComplete").and_then(Value::as_bool) == Some(true)
                && !self.awaiting_tools
                && let Some(done) = self.turns.pop_front()
                && !self.cancelled.contains(&done)
            {
                out.push(RealtimeEvent::Done { tag: done });
            }
            return out;
        }
        if let Some(ids) = e.pointer("/toolCallCancellation/ids") {
            tracing::debug!(ids = %ids, "live tool calls cancelled");
        }
        if let Some(left) = e.pointer("/goAway/timeLeft") {
            tracing::warn!(time_left = %left, "live connection will close soon");
        }
        out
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
                        failed = Some(format!("live send failed: {e}"));
                        break;
                    }
                }
                if let Some(f) = failed { break f; }
            }
            m = stream.next() => {
                let msg = match m {
                    Some(Ok(Message::Close(frame))) => {
                        let reason = frame.map(|f| f.reason.to_string()).unwrap_or_default();
                        break format!("provider closed the connection: {}",
                            reason.chars().take(200).collect::<String>());
                    }
                    None => break "provider closed the connection".to_owned(),
                    Some(Err(e)) => break format!("live receive failed: {e}"),
                    Some(Ok(m)) => m,
                };
                let value = match decode(msg) {
                    Some(Ok(v)) => v,
                    Some(Err(e)) => {
                        tracing::warn!(error = %e, "live message ignored");
                        continue;
                    }
                    None => continue,
                };
                for ev in state.event(&value) {
                    if events.send(ev).await.is_err() {
                        return;
                    }
                }
            }
        }
    };
    // Replies still owed end with the connection.
    for tag in state.turns.drain(..) {
        if !state.cancelled.contains(&tag) {
            let _ = events
                .send(RealtimeEvent::Failed {
                    tag,
                    reason: reason.clone(),
                })
                .await;
        }
    }
    let _ = sink.close().await;
    let _ = events.send(RealtimeEvent::Closed { reason }).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio_part(samples: &[i16]) -> Value {
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        json!({"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": B64.encode(bytes)}})
    }

    #[test]
    fn camera_frames_stream_as_realtime_video_at_once() {
        let mut s = State::default();
        let image = crate::ImageInput {
            media_type: "image/jpeg".into(),
            data: vec![0xFF, 0xD8, 0xFF, 0xD9].into(),
        };
        let out = s.command(RealtimeCommand::Image(image));
        assert_eq!(
            out,
            vec![
                json!({"realtimeInput": {"video": {"data": "/9j/2Q==", "mimeType": "image/jpeg"}}})
            ]
        );
    }

    #[test]
    fn an_utterance_is_sent_as_one_activity_when_its_reply_is_requested() {
        let mut s = State::default();
        assert!(
            s.command(RealtimeCommand::UserAudio(vec![1; AUDIO_PIECE + 5]))
                .is_empty()
        );
        let out = s.command(RealtimeCommand::Respond { tag: 1 });
        assert_eq!(out.len(), 4);
        assert_eq!(out[0], json!({"realtimeInput": {"activityStart": {}}}));
        assert_eq!(
            out[1]["realtimeInput"]["audio"]["mimeType"],
            "audio/pcm;rate=16000"
        );
        let tail = B64
            .decode(out[2]["realtimeInput"]["audio"]["data"].as_str().unwrap())
            .unwrap();
        assert_eq!(tail.len(), 10);
        assert_eq!(out[3], json!({"realtimeInput": {"activityEnd": {}}}));
    }

    #[test]
    fn a_typed_turn_completes_a_client_turn() {
        let mut s = State::default();
        s.command(RealtimeCommand::UserText("hi".into()));
        let out = s.command(RealtimeCommand::Respond { tag: 2 });
        assert_eq!(
            out,
            vec![
                json!({"clientContent": {"turns": [{"role": "user", "parts": [{"text": "hi"}]}], "turnComplete": true}})
            ]
        );
    }

    #[test]
    fn content_belongs_to_the_oldest_open_turn_and_cancelled_turns_are_dropped() {
        let mut s = State::default();
        s.command(RealtimeCommand::UserText("a".into()));
        s.command(RealtimeCommand::Respond { tag: 1 });
        let ev = s.event(&json!({"serverContent": {"modelTurn": {"parts": [audio_part(&[3, 4])]}, "outputTranscription": {"text": "Hi"}}}));
        assert_eq!(
            ev,
            vec![
                RealtimeEvent::Audio {
                    tag: 1,
                    samples: vec![3, 4]
                },
                RealtimeEvent::Text {
                    tag: 1,
                    text: "Hi".into()
                },
            ]
        );
        // Cancelling interrupts with an open activity, which the next utterance continues.
        let out = s.command(RealtimeCommand::Cancel { tag: 1 });
        assert_eq!(out, vec![json!({"realtimeInput": {"activityStart": {}}})]);
        s.command(RealtimeCommand::UserAudio(vec![1, 2]));
        let out = s.command(RealtimeCommand::Respond { tag: 2 });
        assert_eq!(out.len(), 2, "no second activityStart: {out:?}");
        assert!(
            s.event(&json!({"serverContent": {"modelTurn": {"parts": [audio_part(&[9])]}}}))
                .is_empty()
        );
        assert!(
            s.event(&json!({"serverContent": {"interrupted": true}}))
                .is_empty()
        );
        assert!(
            s.event(&json!({"serverContent": {"turnComplete": true}}))
                .is_empty()
        );
        let ev = s.event(&json!({"serverContent": {"modelTurn": {"parts": [audio_part(&[5])]}}}));
        assert_eq!(
            ev,
            vec![RealtimeEvent::Audio {
                tag: 2,
                samples: vec![5]
            }]
        );
        let ev =
            s.event(&json!({"serverContent": {"generationComplete": true, "turnComplete": true}}));
        assert_eq!(ev, vec![RealtimeEvent::Done { tag: 2 }]);
    }

    #[test]
    fn a_tool_call_ends_the_round_and_the_same_turn_continues_after_the_response() {
        let mut s = State::default();
        s.command(RealtimeCommand::UserText("keys?".into()));
        s.command(RealtimeCommand::Respond { tag: 4 });
        let ev = s.event(&json!({"toolCall": {"functionCalls": [{"id": "fc1", "name": "lookup", "args": {"q": "keys"}}]}}));
        assert_eq!(
            ev,
            vec![
                RealtimeEvent::ToolCall {
                    tag: 4,
                    call: ToolCall {
                        id: "fc1".into(),
                        name: "lookup".into(),
                        arguments: "{\"q\":\"keys\"}".into()
                    }
                },
                RealtimeEvent::Done { tag: 4 },
            ]
        );
        // A turn end while tools run does not end the reply.
        assert!(
            s.event(&json!({"serverContent": {"turnComplete": true}}))
                .is_empty()
        );
        let out = s.command(RealtimeCommand::ToolResult {
            call_id: "fc1".into(),
            output: "a blue key".into(),
        });
        assert_eq!(
            out,
            vec![
                json!({"toolResponse": {"functionResponses": [{"id": "fc1", "response": {"result": "a blue key"}}]}})
            ]
        );
        assert!(s.command(RealtimeCommand::Respond { tag: 4 }).is_empty());
        let ev = s.event(&json!({"serverContent": {"outputTranscription": {"text": "Found."}, "turnComplete": true}}));
        assert_eq!(
            ev,
            vec![
                RealtimeEvent::Text {
                    tag: 4,
                    text: "Found.".into()
                },
                RealtimeEvent::Done { tag: 4 }
            ]
        );
    }

    #[test]
    fn setup_turns_provider_activity_detection_off() {
        let g = GeminiLive::new("gemini-4-live", GEMINI_LIVE_URL, None);
        let msg = g.setup_message(&RealtimeSetup {
            instructions: "Be brief.".into(),
            tools: vec![crate::ToolSpec {
                name: "f".into(),
                description: "d".into(),
                parameters: json!({"type": "object"}),
            }],
            voice: Some("Kore".into()),
            audio_output: true,
        });
        let s = &msg["setup"];
        assert_eq!(s["model"], "models/gemini-4-live");
        assert_eq!(
            s["generationConfig"]["responseModalities"],
            json!(["AUDIO"])
        );
        assert_eq!(
            s["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
            "Kore"
        );
        assert_eq!(
            s["realtimeInputConfig"]["automaticActivityDetection"]["disabled"],
            true
        );
        assert_eq!(s["systemInstruction"]["parts"][0]["text"], "Be brief.");
        assert_eq!(s["tools"][0]["functionDeclarations"][0]["name"], "f");
        assert_eq!(s["outputAudioTranscription"], json!({}));
        assert_eq!(g.name(), "gemini-4-live");
    }
}
