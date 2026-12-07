//! The world stream of a session (`world.stream`): one task owns the model connection.
//!
//! The reducer decides (episodes, pause, which actions count); this task only carries its
//! decisions to the model and the model's frames to the client. Frames bypass the reducer and
//! never wait: one the transport has not taken yet is dropped, and frame `seq` gaps show it.
//! Frames of an episode older than the newest `reset` are never sent, and neither are frames
//! that arrive while the stream is paused (a model that cannot pause keeps generating).

use semafore_core::protocol::binary::{self, WorldFrame as WireFrame};
use semafore_core::protocol::{WorldCapabilities, WorldCodec, WorldOutputFormat};
use semafore_core::reducer::Event;
use semafore_models::world::{
    FrameCodec, WorldAction, WorldControl, WorldEvent, WorldModel, WorldSetup,
};
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

/// `binary_id` of the runtime's world frames.
pub const WORLD_BINARY_ID: u16 = 2;

/// World frames waiting for the transport. Two absorb jitter; more would only add latency.
pub(crate) const WORLD_OUT_QUEUE: usize = 2;

/// What the driver tells the world task, in the reducer's order.
#[derive(Debug)]
pub(crate) enum WorldCommand {
    Reset {
        episode: u64,
        prompt: Option<String>,
        seed: Option<u64>,
    },
    Pause(bool),
}

/// The driver's handle on the world task.
pub(crate) struct WorldLink {
    /// Newest action; the task forwards it to the model, which samples it each tick.
    pub(crate) actions: watch::Sender<Option<WorldAction>>,
    pub(crate) commands: mpsc::UnboundedSender<WorldCommand>,
}

impl WorldLink {
    pub(crate) fn action(&self, seq: u64, value: Value) {
        self.actions.send_replace(Some(WorldAction { seq, value }));
    }
}

/// The wire format of `model`'s stream.
pub(crate) fn output_format(model: &dyn WorldModel) -> WorldOutputFormat {
    let format = model.format();
    let caps = model.capabilities();
    WorldOutputFormat {
        binary_id: WORLD_BINARY_ID,
        model: model.name().to_owned(),
        codec: match format.codec {
            FrameCodec::Jpeg => WorldCodec::Jpeg,
            FrameCodec::Png => WorldCodec::Png,
            FrameCodec::Webp => WorldCodec::Webp,
            FrameCodec::Rgb24 => WorldCodec::Rgb24,
        },
        width: format.width,
        height: format.height,
        fps: format.fps,
        capabilities: WorldCapabilities {
            reset: caps.reset,
            pause: caps.pause,
            text_prompt: caps.text_prompt,
            action_schema: caps.action_schema,
        },
    }
}

/// Opens the model at episode 1 and runs the stream until the session ends or the model
/// closes.
pub(crate) fn spawn(
    model: Arc<dyn WorldModel>,
    setup: WorldSetup,
    out: mpsc::Sender<Vec<u8>>,
    events: mpsc::Sender<Event>,
    cancel: CancellationToken,
) -> WorldLink {
    let (actions, actions_rx) = watch::channel(None);
    let (commands, commands_rx) = mpsc::unbounded_channel();
    let task = Stream {
        model,
        out,
        events,
        cancel,
    };
    tokio::spawn(task.run(setup, actions_rx, commands_rx));
    WorldLink { actions, commands }
}

struct Stream {
    model: Arc<dyn WorldModel>,
    out: mpsc::Sender<Vec<u8>>,
    events: mpsc::Sender<Event>,
    cancel: CancellationToken,
}

impl Stream {
    async fn closed(&self, reason: String) {
        let _ = self.events.send(Event::WorldClosed { reason }).await;
    }

    async fn run(
        self,
        setup: WorldSetup,
        mut actions: watch::Receiver<Option<WorldAction>>,
        mut commands: mpsc::UnboundedReceiver<WorldCommand>,
    ) {
        let can_pause = self.model.capabilities().pause;
        let conn = tokio::select! {
            () = self.cancel.cancelled() => return,
            c = self.model.connect(setup, self.cancel.child_token()) => c,
        };
        let mut conn = match conn {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error = %e, "world model did not connect");
                return self.closed(format!("connect failed: {e}")).await;
            }
        };
        let (mut episode, mut paused, mut dropped) = (1u64, false, 0u64);
        loop {
            tokio::select! {
                biased;
                () = self.cancel.cancelled() => return,
                Ok(()) = actions.changed() => {
                    let newest = actions.borrow_and_update().clone();
                    conn.actions.send_replace(newest);
                }
                Some(cmd) = commands.recv() => {
                    let control = match cmd {
                        WorldCommand::Reset { episode: next, prompt, seed } => {
                            (episode, paused) = (next, false);
                            WorldControl::Reset {
                                episode: next,
                                setup: WorldSetup { prompt, image: None, seed },
                            }
                        }
                        WorldCommand::Pause(p) => {
                            paused = p;
                            if !can_pause {
                                continue;
                            }
                            if p { WorldControl::Pause } else { WorldControl::Resume }
                        }
                    };
                    if conn.control.send(control).await.is_err() {
                        return self.closed("the world model stopped taking control".into()).await;
                    }
                }
                ev = conn.events.recv() => match ev {
                    Some(WorldEvent::Frame(f)) => {
                        if f.episode != episode || paused {
                            continue;
                        }
                        let bytes = binary::encode_world(&WireFrame {
                            binary_id: WORLD_BINARY_ID,
                            episode: f.episode,
                            seq: f.seq,
                            action_seq: f.action_seq,
                            pts_ms: f.pts_ms,
                            payload: &f.payload,
                        });
                        match self.out.try_send(bytes) {
                            Ok(()) => {}
                            Err(mpsc::error::TrySendError::Full(_)) => {
                                dropped += 1;
                                tracing::trace!(dropped, "world frame dropped; transport busy");
                            }
                            Err(mpsc::error::TrySendError::Closed(_)) => return,
                        }
                    }
                    Some(WorldEvent::Failed { episode: e, reason }) => {
                        let _ = self.events.send(Event::WorldFailed { episode: e, reason }).await;
                    }
                    Some(WorldEvent::Closed { reason }) => return self.closed(reason).await,
                    None => return self.closed("the world model ended".into()).await,
                },
            }
        }
    }
}
