//! OpenAI-compatible streaming chat (`POST {base_url}/chat/completions`, `stream: true`).
//!
//! Works with OpenAI and with OpenAI-compatible servers such as vLLM, including vLLM served on
//! Semafore. Tool-call fragments are assembled by index and emitted when the stream finishes.

use crate::{
    BoxFuture, Capabilities, ChatMessage, ChatModel, ChatRequest, ModelError, ModelEvent, Role,
    ToolCall,
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Clone)]
pub struct OpenAiCompatible {
    model: String,
    base_url: String,
    api_key: Option<String>,
    vision: bool,
    client: reqwest::Client,
}

impl std::fmt::Debug for OpenAiCompatible {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the API key.
        f.debug_struct("OpenAiCompatible")
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .field("vision", &self.vision)
            .finish()
    }
}

impl OpenAiCompatible {
    /// `api_key` is optional: self-hosted vLLM usually needs none.
    pub fn new(
        model: impl Into<String>,
        base_url: impl Into<String>,
        api_key: Option<String>,
    ) -> Result<Self, ModelError> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| ModelError::Config(e.to_string()))?;
        Ok(Self {
            model: model.into(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            api_key: api_key.filter(|k| !k.is_empty()),
            vision: false,
            client,
        })
    }

    /// Declares that the model accepts images. User messages with images are then sent as
    /// content parts (`text` and `image_url` with a `data:` URL).
    #[must_use]
    pub fn with_vision(mut self, vision: bool) -> Self {
        self.vision = vision;
        self
    }

    /// Reads the key from the named environment variable, if it is set.
    pub fn from_env(
        model: impl Into<String>,
        base_url: impl Into<String>,
        api_key_env: &str,
    ) -> Result<Self, ModelError> {
        Self::new(model, base_url, std::env::var(api_key_env).ok())
    }

    pub fn request_body(&self, request: &ChatRequest) -> Value {
        let vision = self.vision;
        let messages: Vec<Value> = request
            .messages
            .iter()
            .map(|m| message_json(m, vision))
            .collect();
        let mut body = json!({"model": self.model, "messages": messages, "stream": true});
        if !request.tools.is_empty() {
            body["tools"] = request
                .tools
                .iter()
                .map(|t| json!({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}))
                .collect();
        }
        if let Some(m) = request.max_tokens {
            body["max_tokens"] = json!(m);
        }
        if let Some(t) = request.temperature {
            body["temperature"] = json!(t);
        }
        body
    }
}

fn message_json(m: &ChatMessage, vision: bool) -> Value {
    let role = match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let content = if vision && m.role == Role::User && !m.images.is_empty() {
        let mut parts = vec![json!({"type": "text", "text": m.content})];
        parts.extend(
            m.images
                .iter()
                .map(|i| json!({"type": "image_url", "image_url": {"url": i.data_url()}})),
        );
        Value::Array(parts)
    } else {
        json!(m.content)
    };
    let mut v = json!({"role": role, "content": content});
    if !m.tool_calls.is_empty() {
        v["tool_calls"] = m
            .tool_calls
            .iter()
            .map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}))
            .collect();
    }
    if let Some(id) = &m.tool_call_id {
        v["tool_call_id"] = json!(id);
    }
    v
}

/// Incremental parser for the server-sent events of a chat completion stream.
#[derive(Default)]
pub struct SseParser {
    buffer: String,
    calls: BTreeMap<u64, ToolCall>,
    done: bool,
}

impl SseParser {
    /// Feeds bytes and returns the text events completed by them.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<ModelEvent>, ModelError> {
        self.buffer.push_str(&String::from_utf8_lossy(bytes));
        let mut out = Vec::new();
        while let Some(pos) = self.buffer.find('\n') {
            let line: String = self.buffer.drain(..=pos).collect();
            let line = line.trim_end_matches(['\r', '\n']);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                self.done = true;
                continue;
            }
            if data.is_empty() {
                continue;
            }
            let chunk: Value =
                serde_json::from_str(data).map_err(|e| ModelError::Protocol(e.to_string()))?;
            if let Some(err) = chunk.get("error") {
                return Err(ModelError::Protocol(err.to_string()));
            }
            let Some(delta) = chunk.pointer("/choices/0/delta") else {
                continue;
            };
            if let Some(text) = delta.get("content").and_then(Value::as_str)
                && !text.is_empty()
            {
                out.push(ModelEvent::Text(text.to_owned()));
            }
            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for c in calls {
                    let index = c.get("index").and_then(Value::as_u64).unwrap_or(0);
                    let entry = self.calls.entry(index).or_insert_with(|| ToolCall {
                        id: String::new(),
                        name: String::new(),
                        arguments: String::new(),
                    });
                    if let Some(id) = c.get("id").and_then(Value::as_str) {
                        entry.id = id.to_owned();
                    }
                    if let Some(name) = c.pointer("/function/name").and_then(Value::as_str) {
                        entry.name.push_str(name);
                    }
                    if let Some(args) = c.pointer("/function/arguments").and_then(Value::as_str) {
                        entry.arguments.push_str(args);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Completed tool calls, in index order. Call once the stream has ended.
    pub fn finish(&mut self) -> Vec<ModelEvent> {
        std::mem::take(&mut self.calls)
            .into_iter()
            .map(|(i, mut c)| {
                if c.id.is_empty() {
                    c.id = format!("call_{i}");
                }
                ModelEvent::ToolCall(c)
            })
            .collect()
    }

    pub fn is_done(&self) -> bool {
        self.done
    }
}

impl ChatModel for OpenAiCompatible {
    fn name(&self) -> &str {
        &self.model
    }

    fn capabilities(&self) -> Capabilities {
        // Dropping the HTTP response closes the connection, which stops generation server-side.
        Capabilities {
            streaming: true,
            tool_calls: true,
            cancel: true,
            vision: self.vision,
        }
    }

    fn stream(
        &self,
        request: ChatRequest,
        events: mpsc::Sender<ModelEvent>,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<(), ModelError>> {
        let body = self.request_body(&request);
        let url = format!("{}/chat/completions", self.base_url);
        let mut req = self.client.post(url).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        Box::pin(async move {
            let response = tokio::select! {
                _ = cancel.cancelled() => return Ok(()),
                r = req.send() => r.map_err(|e| ModelError::Request(e.to_string()))?,
            };
            let status = response.status();
            if !status.is_success() {
                let body = response.text().await.unwrap_or_default();
                let body: String = body.chars().take(500).collect();
                return Err(ModelError::Status {
                    status: status.as_u16(),
                    body,
                });
            }
            let mut stream = response.bytes_stream();
            let mut parser = SseParser::default();
            loop {
                let next = tokio::select! {
                    _ = cancel.cancelled() => return Ok(()),
                    n = stream.next() => n,
                };
                let Some(chunk) = next else { break };
                let chunk = chunk.map_err(|e| ModelError::Request(e.to_string()))?;
                for event in parser.feed(&chunk)? {
                    if events.send(event).await.is_err() {
                        return Ok(());
                    }
                }
                if parser.is_done() {
                    break;
                }
            }
            for event in parser.finish() {
                if events.send(event).await.is_err() {
                    return Ok(());
                }
            }
            Ok(())
        })
    }
}
