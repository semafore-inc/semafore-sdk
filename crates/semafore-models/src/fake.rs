//! Scripted model for deterministic tests and offline development.

use crate::{
    BoxFuture, Capabilities, ChatModel, ChatRequest, ModelError, ModelEvent, Role, ToolCall,
};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// One step of a scripted reply.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FakeStep {
    /// Emit text after waiting `delay_ms` on the runtime clock.
    Text {
        text: String,
        #[serde(default)]
        delay_ms: u64,
    },
    /// Request a tool call.
    ToolCall {
        name: String,
        arguments: serde_json::Value,
    },
    /// Echo the last user message word by word, `delay_ms` apart.
    Echo {
        #[serde(default)]
        delay_ms: u64,
    },
    /// Describe the images on the last user message: `2 images: image/jpeg 48000 bytes, ...`,
    /// or `no images`. Lets tests see what a vision model was shown.
    Images,
}

/// Plays one script per call, in order; the last script repeats. With no scripts it echoes.
///
/// A script that follows a tool call can use `{tool}` in its text, which is replaced by the
/// most recent tool result in the request.
#[derive(Clone)]
pub struct FakeModel {
    name: String,
    scripts: Arc<Vec<Vec<FakeStep>>>,
    calls: Arc<AtomicUsize>,
    vision: bool,
    requests: Arc<Mutex<Vec<ChatRequest>>>,
}

impl FakeModel {
    pub fn new(scripts: Vec<Vec<FakeStep>>) -> Self {
        Self {
            name: "fake".into(),
            scripts: Arc::new(scripts),
            calls: Arc::new(AtomicUsize::new(0)),
            vision: false,
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Declares vision, so the runtime attaches camera stills to its requests.
    #[must_use]
    pub fn with_vision(mut self, vision: bool) -> Self {
        self.vision = vision;
        self
    }

    /// Every request received so far, in order (shared between clones).
    pub fn requests(&self) -> Vec<ChatRequest> {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Echoes the user word by word.
    pub fn echo(delay_ms: u64) -> Self {
        Self::new(vec![vec![FakeStep::Echo { delay_ms }]])
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl ChatModel for FakeModel {
    fn name(&self) -> &str {
        &self.name
    }

    fn capabilities(&self) -> Capabilities {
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
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(request.clone());
        let script = if self.scripts.is_empty() {
            vec![FakeStep::Echo { delay_ms: 0 }]
        } else {
            self.scripts[n.min(self.scripts.len() - 1)].clone()
        };
        Box::pin(async move {
            let last_user = request
                .messages
                .iter()
                .rev()
                .find(|m| m.role == Role::User)
                .map(|m| m.content.clone())
                .unwrap_or_default();
            let images = request
                .messages
                .iter()
                .rev()
                .find(|m| m.role == Role::User)
                .map(|m| {
                    m.images
                        .iter()
                        .map(|i| format!("{} {} bytes", i.media_type, i.data.len()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let last_tool = request
                .messages
                .iter()
                .rev()
                .find(|m| m.role == Role::Tool)
                .map(|m| m.content.clone())
                .unwrap_or_default();
            let mut call_seq = 0;
            for step in script {
                let items: Vec<(u64, ModelEvent)> = match step {
                    FakeStep::Text { text, delay_ms } => {
                        vec![(
                            delay_ms,
                            ModelEvent::Text(text.replace("{tool}", &last_tool)),
                        )]
                    }
                    FakeStep::ToolCall { name, arguments } => {
                        call_seq += 1;
                        vec![(
                            0,
                            ModelEvent::ToolCall(ToolCall {
                                id: format!("call_{n}_{call_seq}"),
                                name,
                                arguments: arguments.to_string(),
                            }),
                        )]
                    }
                    FakeStep::Images => {
                        let text = match images.len() {
                            0 => "no images".to_owned(),
                            1 => format!("1 image: {}", images[0]),
                            n => format!("{n} images: {}", images.join(", ")),
                        };
                        vec![(0, ModelEvent::Text(text))]
                    }
                    FakeStep::Echo { delay_ms } => last_user
                        .split_inclusive(' ')
                        .map(|w| (delay_ms, ModelEvent::Text(w.to_owned())))
                        .collect(),
                };
                for (delay, event) in items {
                    if delay > 0 {
                        tokio::select! {
                            _ = cancel.cancelled() => return Ok(()),
                            _ = tokio::time::sleep(Duration::from_millis(delay)) => {}
                        }
                    }
                    if cancel.is_cancelled() || events.send(event).await.is_err() {
                        return Ok(());
                    }
                }
            }
            Ok(())
        })
    }
}
