//! Chat and speech models written in Python, behind the same traits as the Rust providers.
//!
//! The runtime calls a coroutine on the agent's loop (`_stream` or `_synthesize` on the
//! Python wrapper) and hands it a [`PySink`]. The coroutine pushes text, tool calls or audio
//! into the sink as the provider produces them; the runtime forwards each item as it arrives.
//! Cancelling the generation cancels the Python task, exactly like a handler.

use crate::hooks::call_on_loop;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use semafore_models::{
    BoxFuture, Capabilities, ChatModel, ChatRequest, ModelError, ModelEvent, SpeechFormat,
    SpeechModel, SpeechRequest, ToolCall,
};
use serde_json::{Value, json};
use std::future::Future;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// One item a Python provider produced.
enum SinkItem {
    Text(String),
    Call(ToolCall),
    Audio(Vec<i16>),
}

/// Where a Python provider puts what it produces. Every method returns `False` once the
/// runtime no longer wants output (the generation ended), so the provider can stop.
#[pyclass(name = "Sink", module = "semafore._native", frozen)]
pub struct PySink {
    tx: mpsc::UnboundedSender<SinkItem>,
}

#[pymethods]
impl PySink {
    /// A piece of reply text.
    fn text(&self, text: String) -> bool {
        text.is_empty() || self.tx.send(SinkItem::Text(text)).is_ok()
    }

    /// A complete tool call; `arguments` is a JSON object as text.
    fn tool_call(&self, id: String, name: String, arguments: String) -> bool {
        self.tx
            .send(SinkItem::Call(ToolCall {
                id,
                name,
                arguments,
            }))
            .is_ok()
    }

    /// Mono `s16le` PCM at the speech model's rate; any whole number of samples.
    fn audio(&self, pcm: &[u8]) -> PyResult<bool> {
        if !pcm.len().is_multiple_of(2) {
            return Err(PyValueError::new_err("PCM must hold whole 16-bit samples"));
        }
        let samples = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect::<Vec<_>>();
        Ok(samples.is_empty() || self.tx.send(SinkItem::Audio(samples)).is_ok())
    }
}

/// A Python object with the coroutine the runtime calls, and the loop it runs on.
#[derive(Clone)]
struct Target {
    object: Arc<Py<PyAny>>,
    event_loop: Arc<Py<PyAny>>,
}

impl Target {
    /// Calls `object.<method>(arg, sink)` and forwards each sink item to `forward` until the
    /// coroutine returns or `cancel` fires (which cancels the Python task).
    fn run<F, Fut>(
        &self,
        method: &'static str,
        arg: Value,
        cancel: CancellationToken,
        mut forward: F,
    ) -> BoxFuture<Result<(), ModelError>>
    where
        F: FnMut(SinkItem) -> Fut + Send + 'static,
        Fut: Future<Output = bool> + Send,
    {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let arg = arg.to_string();
        let call = call_on_loop(
            self.object.clone(),
            self.event_loop.clone(),
            None,
            method,
            move |py| {
                PyTuple::new(
                    py,
                    [
                        arg.into_pyobject(py)?.into_any(),
                        Bound::new(py, PySink { tx })?.into_any(),
                    ],
                )
            },
        );
        Box::pin(async move {
            tokio::pin!(call);
            loop {
                tokio::select! {
                    // Biased: cancellation first, then queued items, and only then the result,
                    // so every item pushed before the coroutine returned is forwarded.
                    biased;
                    () = cancel.cancelled() => return Ok(()),
                    item = rx.recv() => {
                        let Some(item) = item else { break };
                        let more = tokio::select! {
                            () = cancel.cancelled() => return Ok(()),
                            more = forward(item) => more,
                        };
                        if !more {
                            return Ok(());
                        }
                    }
                    result = &mut call => return result.map(drop).map_err(ModelError::Request),
                }
            }
            // The sink was dropped before the call finished: wait for its result.
            call.await.map(drop).map_err(ModelError::Request)
        })
    }
}

/// A chat model implemented in Python (`semafore.models.ChatProvider`).
pub struct PyChatModel {
    name: String,
    capabilities: Capabilities,
    target: Target,
}

impl PyChatModel {
    pub fn new(
        object: Py<PyAny>,
        event_loop: Py<PyAny>,
        name: String,
        tool_calls: bool,
        vision: bool,
    ) -> Self {
        Self {
            name,
            capabilities: Capabilities {
                streaming: true,
                tool_calls,
                cancel: true,
                vision,
            },
            target: Target {
                object: Arc::new(object),
                event_loop: Arc::new(event_loop),
            },
        }
    }
}

/// The request as the Python side reads it; images travel as base64 with their media type.
pub(crate) fn request_json(request: &ChatRequest) -> Value {
    let messages = request
        .messages
        .iter()
        .map(|m| {
            let mut v = serde_json::to_value(m).unwrap_or(Value::Null);
            if !m.images.is_empty() {
                let images = m
                    .images
                    .iter()
                    .map(|i| {
                        let url = i.data_url();
                        let b64 = url.split_once(',').map_or("", |(_, b)| b).to_owned();
                        json!({"media_type": i.media_type, "data": b64})
                    })
                    .collect::<Vec<_>>();
                v["images"] = Value::Array(images);
            }
            v
        })
        .collect::<Vec<_>>();
    json!({
        "messages": messages,
        "tools": request.tools,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "context": request.context,
    })
}

impl ChatModel for PyChatModel {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> Capabilities {
        self.capabilities
    }

    fn stream(
        &self,
        request: ChatRequest,
        events: mpsc::Sender<ModelEvent>,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<(), ModelError>> {
        let tool_calls = self.capabilities.tool_calls;
        self.target
            .run("_stream", request_json(&request), cancel, move |item| {
                let events = events.clone();
                async move {
                    let event = match item {
                        SinkItem::Text(t) => ModelEvent::Text(t),
                        SinkItem::Call(c) if tool_calls => ModelEvent::ToolCall(c),
                        SinkItem::Call(_) | SinkItem::Audio(_) => return true,
                    };
                    events.send(event).await.is_ok()
                }
            })
    }
}

/// A speech model implemented in Python (`semafore.models.SpeechProvider`).
pub struct PySpeechModel {
    name: String,
    sample_rate: u32,
    target: Target,
}

impl PySpeechModel {
    pub fn new(object: Py<PyAny>, event_loop: Py<PyAny>, name: String, sample_rate: u32) -> Self {
        Self {
            name,
            sample_rate,
            target: Target {
                object: Arc::new(object),
                event_loop: Arc::new(event_loop),
            },
        }
    }
}

impl SpeechModel for PySpeechModel {
    fn name(&self) -> &str {
        &self.name
    }

    fn format(&self) -> SpeechFormat {
        SpeechFormat {
            sample_rate: self.sample_rate,
        }
    }

    fn synthesize(
        &self,
        request: SpeechRequest,
        audio: mpsc::Sender<Vec<i16>>,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<(), ModelError>> {
        let arg = json!({"text": request.text, "voice": request.voice,"context":request.context});
        self.target.run("_synthesize", arg, cancel, move |item| {
            let audio = audio.clone();
            async move {
                match item {
                    SinkItem::Audio(samples) => audio.send(samples).await.is_ok(),
                    SinkItem::Text(_) | SinkItem::Call(_) => true,
                }
            }
        })
    }
}
