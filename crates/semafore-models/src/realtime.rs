//! Realtime duplex models: speech in, speech and its transcript out, over one long connection.
//!
//! A [`RealtimeModel`] replaces the transcriber, chat model and speech model of a turn. The
//! runtime keeps turn taking: its own speech detection, echo cancellation and barge-in decide
//! when the user has finished and when a reply is interrupted, so every provider behaves the
//! same way whatever its own voice activity detection does (providers run with theirs off).
//!
//! The runtime drives a connection with [`RealtimeCommand`]s and reads [`RealtimeEvent`]s. Each
//! reply carries a `tag` (the runtime's output generation): a provider answers `Respond { tag }`
//! with events for that tag only, and drops everything of a tag after `Cancel { tag }`.

use crate::{BoxFuture, ImageInput, ModelError, ToolCall, ToolSpec};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Audio rates a realtime model consumes and produces (mono `s16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RealtimeFormat {
    pub input_rate: u32,
    pub output_rate: u32,
}

/// What a realtime provider can do. The runtime adapts to these, never to model names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RealtimeCapabilities {
    pub tool_calls: bool,
    /// Can cut its own record of a reply to what the user actually heard.
    pub truncate: bool,
    /// Reports a transcript of user audio.
    pub input_transcript: bool,
    /// Sees camera frames ([`RealtimeCommand::Image`]).
    pub video_input: bool,
}

/// How a connection is set up.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RealtimeSetup {
    pub instructions: String,
    pub tools: Vec<ToolSpec>,
    pub voice: Option<String>,
    /// Reply with audio. When false the model replies with text only.
    pub audio_output: bool,
}

/// Runtime → provider.
#[derive(Clone, Debug, PartialEq)]
pub enum RealtimeCommand {
    /// Replace the instructions (system prompt and rendered context).
    Instructions(String),
    /// One complete user utterance at [`RealtimeFormat::input_rate`], added as one user item.
    UserAudio(Vec<i16>),
    /// A typed user message.
    UserText(String),
    /// A camera frame, sent as each still is accepted (at most `visual_samples_per_second`),
    /// only to models with [`RealtimeCapabilities::video_input`]. Providers with a video input
    /// stream forward it at once; providers that take images on messages keep the newest one
    /// for the next reply.
    Image(ImageInput),
    /// Reply to the conversation so far. Also continues a reply after its tool results.
    Respond { tag: u64 },
    /// Stop the reply `tag` and drop its remaining events.
    Cancel { tag: u64 },
    /// The user heard only the first `played_ms` of reply `tag`'s audio.
    Truncate { tag: u64, played_ms: u64 },
    /// The result of a tool call, before the next `Respond` of the same tag.
    ToolResult { call_id: String, output: String },
}

/// Provider → runtime.
#[derive(Clone, Debug, PartialEq)]
pub enum RealtimeEvent {
    /// What the user said in their last audio item.
    InputTranscript(String),
    /// Transcript (or text) of reply `tag`.
    Text {
        tag: u64,
        text: String,
    },
    /// Audio of reply `tag` at [`RealtimeFormat::output_rate`].
    Audio {
        tag: u64,
        samples: Vec<i16>,
    },
    ToolCall {
        tag: u64,
        call: ToolCall,
    },
    /// Reply `tag` ended. If it made tool calls, the runtime sends results and responds again.
    Done {
        tag: u64,
    },
    Failed {
        tag: u64,
        reason: String,
    },
    /// The connection is gone; no further events follow.
    Closed {
        reason: String,
    },
}

/// An open connection. Dropping `commands` closes it.
pub struct RealtimeConnection {
    pub commands: mpsc::Sender<RealtimeCommand>,
    pub events: mpsc::Receiver<RealtimeEvent>,
}

/// A realtime duplex model.
pub trait RealtimeModel: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn format(&self) -> RealtimeFormat;
    fn capabilities(&self) -> RealtimeCapabilities;
    /// Opens a connection. It lives until `commands` is dropped or `cancel` fires.
    fn connect(
        &self,
        setup: RealtimeSetup,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<RealtimeConnection, ModelError>>;
}

/// One scripted reply of [`FakeRealtime`].
#[derive(Clone, Debug, PartialEq)]
pub enum FakeReply {
    /// Speaks `text`: each word is a transcript delta followed by `ms_per_word` of audio.
    Say {
        text: String,
        ms_per_word: u32,
    },
    /// Calls a tool and ends the reply; the next `Respond` of the tag takes the next step.
    Call(ToolCall),
    Fail(String),
}

/// A deterministic realtime model for tests. Replies follow the script in order (then
/// "ok"), audio is a ramp whose sample values count up per reply, and every command received is
/// recorded. Audio pieces are paced by `piece` of virtual (tokio) time, so paused-clock tests
/// can interrupt mid-reply.
#[derive(Clone)]
pub struct FakeRealtime {
    script: Arc<Mutex<VecDeque<FakeReply>>>,
    log: Arc<Mutex<Vec<RealtimeCommand>>>,
    setups: Arc<Mutex<Vec<RealtimeSetup>>>,
    pub format: RealtimeFormat,
    /// Declared capabilities (all on by default).
    pub caps: RealtimeCapabilities,
    /// Audio per event and the pause before it.
    pub piece: Duration,
}

impl FakeRealtime {
    pub fn new(script: Vec<FakeReply>) -> Self {
        Self {
            script: Arc::new(Mutex::new(script.into())),
            log: Arc::new(Mutex::new(Vec::new())),
            setups: Arc::new(Mutex::new(Vec::new())),
            format: RealtimeFormat {
                input_rate: 24_000,
                output_rate: 24_000,
            },
            caps: RealtimeCapabilities {
                tool_calls: true,
                truncate: true,
                input_transcript: true,
                video_input: true,
            },
            piece: Duration::from_millis(20),
        }
    }

    /// Every command received so far, in order.
    pub fn commands(&self) -> Vec<RealtimeCommand> {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Every connection's setup, in order.
    pub fn setups(&self) -> Vec<RealtimeSetup> {
        self.setups
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn next_reply(&self) -> FakeReply {
        self.script
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
            .unwrap_or(FakeReply::Say {
                text: "ok".into(),
                ms_per_word: 100,
            })
    }
}

impl RealtimeModel for FakeRealtime {
    fn name(&self) -> &str {
        "fake-realtime"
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
        let fake = self.clone();
        Box::pin(async move {
            fake.setups
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(setup.clone());
            let (cmd_tx, cmd_rx) = mpsc::channel(64);
            let (ev_tx, ev_rx) = mpsc::channel(256);
            tokio::spawn(fake.serve(setup, cmd_rx, ev_tx, cancel));
            Ok(RealtimeConnection {
                commands: cmd_tx,
                events: ev_rx,
            })
        })
    }
}

impl FakeRealtime {
    async fn serve(
        self,
        setup: RealtimeSetup,
        mut commands: mpsc::Receiver<RealtimeCommand>,
        events: mpsc::Sender<RealtimeEvent>,
        cancel: CancellationToken,
    ) {
        let mut replies = 0u32;
        let mut speaking: Option<(u64, CancellationToken)> = None;
        loop {
            let command = tokio::select! {
                _ = cancel.cancelled() => return,
                c = commands.recv() => match c {
                    Some(c) => c,
                    None => return,
                },
            };
            self.log
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(command.clone());
            match command {
                RealtimeCommand::UserAudio(samples) => {
                    let text = format!("<{} ms of audio>", samples.len() as u64 * 1000 / 24_000);
                    let _ = events.send(RealtimeEvent::InputTranscript(text)).await;
                }
                RealtimeCommand::Respond { tag } => {
                    replies += 1;
                    let stop = cancel.child_token();
                    speaking = Some((tag, stop.clone()));
                    let reply = self.next_reply();
                    tokio::spawn(self.clone().reply(
                        tag,
                        replies,
                        reply,
                        setup.audio_output,
                        events.clone(),
                        stop,
                    ));
                }
                RealtimeCommand::Cancel { tag } => {
                    if let Some((t, stop)) = &speaking
                        && *t == tag
                    {
                        stop.cancel();
                    }
                }
                _ => {}
            }
        }
    }

    async fn reply(
        self,
        tag: u64,
        n: u32,
        reply: FakeReply,
        audio: bool,
        events: mpsc::Sender<RealtimeEvent>,
        stop: CancellationToken,
    ) {
        let send = |e: RealtimeEvent| {
            let events = events.clone();
            let stop = stop.clone();
            async move { !stop.is_cancelled() && events.send(e).await.is_ok() }
        };
        match reply {
            FakeReply::Say { text, ms_per_word } => {
                let rate = self.format.output_rate as u64;
                let piece_ms = self.piece.as_millis().max(1) as u64;
                let mut value = (n as i16).wrapping_mul(1000);
                for word in text.split_inclusive(' ') {
                    if !send(RealtimeEvent::Text {
                        tag,
                        text: word.to_owned(),
                    })
                    .await
                    {
                        return;
                    }
                    if !audio {
                        continue;
                    }
                    let mut left = ms_per_word as u64;
                    while left > 0 {
                        let ms = left.min(piece_ms);
                        left -= ms;
                        tokio::select! {
                            _ = stop.cancelled() => return,
                            _ = tokio::time::sleep(Duration::from_millis(ms)) => {}
                        }
                        let samples: Vec<i16> = (0..rate * ms / 1000)
                            .map(|_| {
                                value = value.wrapping_add(1);
                                value
                            })
                            .collect();
                        if !send(RealtimeEvent::Audio { tag, samples }).await {
                            return;
                        }
                    }
                }
                send(RealtimeEvent::Done { tag }).await;
            }
            FakeReply::Call(call) => {
                if send(RealtimeEvent::ToolCall { tag, call }).await {
                    send(RealtimeEvent::Done { tag }).await;
                }
            }
            FakeReply::Fail(reason) => {
                send(RealtimeEvent::Failed { tag, reason }).await;
            }
        }
    }
}
