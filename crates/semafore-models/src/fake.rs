//! Scripted model for deterministic tests and offline development.

use crate::{
    BoxFuture, Capabilities, ChatModel, ChatRequest, ModelError, ModelEvent, Role, ToolCall,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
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
}

impl FakeModel {
    pub fn new(scripts: Vec<Vec<FakeStep>>) -> Self {
        Self {
            name: "fake".into(),
            scripts: Arc::new(scripts),
            calls: Arc::new(AtomicUsize::new(0)),
        }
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
        }
    }

    fn stream(
        &self,
        request: ChatRequest,
        events: mpsc::Sender<ModelEvent>,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<(), ModelError>> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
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
