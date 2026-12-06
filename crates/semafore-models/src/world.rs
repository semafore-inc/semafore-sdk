//! World models: interactive generative streams. Control inputs go in; frames come out at
//! the model's own rate, whether or not anything new was asked.
//!
//! This is the adapter shape (Plan 30 S3), the third traffic shape beside conversation and
//! control loops: the runtime never reads frames or actions, and providers adapt to it, not
//! the reverse.
//!
//! - **Actions are latest-wins.** They travel on a `watch` channel: a model reads the newest
//!   action at each tick and never sees the ones superseded in between. Each frame reports
//!   the `action_seq` it reflects, so a client can measure input-to-frame latency.
//! - **Generation never waits for a consumer.** A frame that cannot be queued is dropped;
//!   frame `seq` gaps make the drop visible.
//! - **Episodes fence frames.** [`WorldControl::Reset`] starts a new episode; no frame of an
//!   older episode follows the reset's first frame.

use crate::{BoxFuture, ImageInput, ModelError};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

/// How frames are encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCodec {
    Jpeg,
    Png,
    Webp,
    /// Uncompressed 8-bit RGB, row-major.
    Rgb24,
}

/// The stream a world model produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldFormat {
    pub codec: FrameCodec,
    pub width: u32,
    pub height: u32,
    /// Frames per second the model aims for.
    pub fps: u32,
}

/// What a world model can do. The runtime adapts to these, never to model names.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorldCapabilities {
    /// Accepts [`WorldControl::Reset`] without reconnecting.
    pub reset: bool,
    /// Can pause generation (otherwise pausing only stops delivery).
    pub pause: bool,
    /// Takes a text prompt in [`WorldSetup`].
    pub text_prompt: bool,
    /// Takes an image to start from in [`WorldSetup`].
    pub image_prompt: bool,
    /// JSON Schema of an action's `value`, as the model documents it.
    pub action_schema: Value,
}

/// How an episode starts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorldSetup {
    pub prompt: Option<String>,
    pub image: Option<ImageInput>,
    pub seed: Option<u64>,
}

/// One control input. `seq` increases with every action the runtime sends.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldAction {
    pub seq: u64,
    pub value: Value,
}

/// Runtime → provider, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum WorldControl {
    /// Start episode `episode` from `setup`.
    Reset {
        episode: u64,
        setup: WorldSetup,
    },
    Pause,
    Resume,
}

/// One generated frame.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldFrame {
    pub episode: u64,
    /// Counts from 1 within the episode, including frames that were dropped.
    pub seq: u64,
    /// The newest action this frame reflects, if any.
    pub action_seq: Option<u64>,
    /// Model time of the frame since the episode began.
    pub pts_ms: u64,
    pub payload: Arc<[u8]>,
}

/// Provider → runtime.
#[derive(Clone, Debug, PartialEq)]
pub enum WorldEvent {
    Frame(WorldFrame),
    /// The episode failed; a reset may start another.
    Failed {
        episode: u64,
        reason: String,
    },
    /// The connection is gone; nothing follows.
    Closed {
        reason: String,
    },
}

/// An open world. Dropping `control` closes it.
pub struct WorldConnection {
    /// The newest action; the model samples it at each tick.
    pub actions: watch::Sender<Option<WorldAction>>,
    pub control: mpsc::Sender<WorldControl>,
    pub events: mpsc::Receiver<WorldEvent>,
}

/// An interactive world model.
pub trait WorldModel: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn format(&self) -> WorldFormat;
    fn capabilities(&self) -> WorldCapabilities;
    /// Opens a world at episode 1. It lives until `control` is dropped or `cancel` fires.
    fn connect(
        &self,
        setup: WorldSetup,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<WorldConnection, ModelError>>;
}

/// A deterministic world for tests. Each frame is one RGB pixel `[episode, seq, action_seq]`
/// (each modulo 256), paced by tokio time at `fps`, so paused-clock tests can count frames.
/// Frames go out with `try_send`: a full queue drops them, as a real model must.
#[derive(Clone)]
pub struct FakeWorld {
    pub format: WorldFormat,
    /// Frames the event queue holds before new ones are dropped.
    pub queue: usize,
    setups: Arc<Mutex<Vec<WorldSetup>>>,
}

impl Default for FakeWorld {
    fn default() -> Self {
        Self::new(10)
    }
}

impl FakeWorld {
    pub fn new(fps: u32) -> Self {
        Self {
            format: WorldFormat {
                codec: FrameCodec::Rgb24,
                width: 1,
                height: 1,
                fps: fps.max(1),
            },
            queue: 8,
            setups: Arc::default(),
        }
    }

    /// Every setup the world started from, resets included.
    pub fn setups(&self) -> Vec<WorldSetup> {
        self.setups
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn record(&self, setup: WorldSetup) {
        self.setups
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(setup);
    }

    async fn run(
        self,
        mut actions: watch::Receiver<Option<WorldAction>>,
        mut control: mpsc::Receiver<WorldControl>,
        events: mpsc::Sender<WorldEvent>,
        cancel: CancellationToken,
    ) {
        let period = Duration::from_micros(1_000_000 / u64::from(self.format.fps));
        let mut tick = tokio::time::interval(period);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let (mut episode, mut seq, mut paused) = (1u64, 0u64, false);
        let closed = |reason: &str| WorldEvent::Closed {
            reason: reason.into(),
        };
        loop {
            tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    let _ = events.try_send(closed("cancelled"));
                    return;
                }
                c = control.recv() => match c {
                    Some(WorldControl::Reset { episode: next, setup }) => {
                        self.record(setup);
                        (episode, seq) = (next, 0);
                        tick.reset();
                    }
                    Some(WorldControl::Pause) => paused = true,
                    Some(WorldControl::Resume) => paused = false,
                    None => {
                        let _ = events.try_send(closed("control dropped"));
                        return;
                    }
                },
                _ = tick.tick() => {
                    if paused {
                        continue;
                    }
                    seq += 1;
                    let action_seq = actions.borrow_and_update().as_ref().map(|a| a.seq);
                    let byte = |n: u64| u8::try_from(n % 256).unwrap_or(0);
                    let frame = WorldFrame {
                        episode,
                        seq,
                        action_seq,
                        pts_ms: (seq - 1) * 1000 / u64::from(self.format.fps),
                        payload: Arc::from(vec![byte(episode), byte(seq), byte(action_seq.unwrap_or(0))]),
                    };
                    // Never wait for the consumer: a full queue drops this frame.
                    let _ = events.try_send(WorldEvent::Frame(frame));
                }
            }
        }
    }
}

impl WorldModel for FakeWorld {
    fn name(&self) -> &str {
        "fake-world"
    }

    fn format(&self) -> WorldFormat {
        self.format
    }

    fn capabilities(&self) -> WorldCapabilities {
        WorldCapabilities {
            reset: true,
            pause: true,
            text_prompt: true,
            image_prompt: false,
            action_schema: serde_json::json!({
                "type": "object",
                "properties": {"move": {"enum": ["left", "right", "forward", "back"]}},
            }),
        }
    }

    fn connect(
        &self,
        setup: WorldSetup,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<WorldConnection, ModelError>> {
        let world = self.clone();
        Box::pin(async move {
            world.record(setup);
            let (actions, actions_rx) = watch::channel(None);
            let (control, control_rx) = mpsc::channel(16);
            let (events_tx, events) = mpsc::channel(world.queue.max(1));
            tokio::spawn(world.run(actions_rx, control_rx, events_tx, cancel));
            Ok(WorldConnection {
                actions,
                control,
                events,
            })
        })
    }
}
