//! World models for Python agents (`world.stream`): the native fake, and world models written
//! in Python (`semafore.worlds.WorldProvider`).
//!
//! A Python world runs one coroutine, `_run(stream)`, on the agent's loop for the life of the
//! session. It reads the newest action, the episode and whether the stream is paused from
//! [`PyWorldStream`] and pushes frames into it; the stream never blocks it. Resets and pauses
//! arrive from the runtime and change what the stream reports. When the coroutine returns or
//! raises, the world closes for the rest of the session.

use crate::hooks::call_on_loop;
use crate::value_err;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use semafore_models::world::{
    FakeWorld, FrameCodec, WorldAction, WorldCapabilities, WorldConnection, WorldControl,
    WorldEvent, WorldFormat, WorldFrame, WorldModel, WorldSetup,
};
use semafore_models::{BoxFuture, ModelError};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

/// Frames a Python world may have queued before newer ones are dropped.
const FRAME_QUEUE: usize = 4;

/// A world model an agent can stream (`Agent(world=...)`).
#[pyclass(name = "World", module = "semafore._native", frozen)]
pub struct PyWorld {
    pub(crate) inner: Arc<dyn WorldModel>,
}

fn codec(name: &str) -> PyResult<FrameCodec> {
    Ok(match name {
        "jpeg" => FrameCodec::Jpeg,
        "png" => FrameCodec::Png,
        "webp" => FrameCodec::Webp,
        "rgb24" => FrameCodec::Rgb24,
        other => return Err(value_err(format!("unknown world codec {other:?}"))),
    })
}

#[pymethods]
impl PyWorld {
    /// A deterministic world for tests: each frame is one RGB pixel
    /// `[episode, seq, action_seq]` (each modulo 256) at `fps`.
    #[staticmethod]
    #[pyo3(signature = (fps=10))]
    fn fake(fps: u32) -> PyResult<Self> {
        if !(1..=120).contains(&fps) {
            return Err(value_err("fps must be 1 to 120"));
        }
        Ok(Self {
            inner: Arc::new(FakeWorld::new(fps)),
        })
    }

    /// A world written in Python: `provider._run(stream)` runs on `event_loop`.
    #[staticmethod]
    #[pyo3(signature = (provider, event_loop, name, codec_name, width, height, fps, reset, pause, text_prompt, action_schema_json))]
    #[allow(clippy::too_many_arguments)]
    fn python(
        provider: Py<PyAny>,
        event_loop: Py<PyAny>,
        name: String,
        codec_name: &str,
        width: u32,
        height: u32,
        fps: u32,
        reset: bool,
        pause: bool,
        text_prompt: bool,
        action_schema_json: &str,
    ) -> PyResult<Self> {
        if !(1..=120).contains(&fps) {
            return Err(value_err("fps must be 1 to 120"));
        }
        if width == 0 || height == 0 {
            return Err(value_err("width and height must be positive"));
        }
        let action_schema = serde_json::from_str(action_schema_json).map_err(value_err)?;
        Ok(Self {
            inner: Arc::new(PyWorldModel {
                name,
                format: WorldFormat {
                    codec: codec(codec_name)?,
                    width,
                    height,
                    fps,
                },
                caps: WorldCapabilities {
                    reset,
                    pause,
                    text_prompt,
                    image_prompt: false,
                    action_schema,
                },
                provider: Arc::new(provider),
                event_loop: Arc::new(event_loop),
            }),
        })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_owned()
    }

    #[getter]
    fn fps(&self) -> u32 {
        self.inner.format().fps
    }
}

struct PyWorldModel {
    name: String,
    format: WorldFormat,
    caps: WorldCapabilities,
    provider: Arc<Py<PyAny>>,
    event_loop: Arc<Py<PyAny>>,
}

/// What the stream reports to Python, changed by the runtime's control messages.
struct State {
    episode: u64,
    seq: u64,
    setup: WorldSetup,
    paused: bool,
    started: Instant,
}

impl WorldModel for PyWorldModel {
    fn name(&self) -> &str {
        &self.name
    }

    fn format(&self) -> WorldFormat {
        self.format
    }

    fn capabilities(&self) -> WorldCapabilities {
        self.caps.clone()
    }

    fn connect(
        &self,
        setup: WorldSetup,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<WorldConnection, ModelError>> {
        let (actions, actions_rx) = watch::channel(None);
        let (control, control_rx) = mpsc::channel(16);
        let (events_tx, events) = mpsc::channel(FRAME_QUEUE);
        let state = Arc::new(Mutex::new(State {
            episode: 1,
            seq: 0,
            setup,
            paused: false,
            started: Instant::now(),
        }));
        tokio::spawn(apply_control(control_rx, state.clone()));
        let stream = PyWorldStream {
            state,
            actions: actions_rx,
            events: events_tx.clone(),
        };
        let call = call_on_loop(
            self.provider.clone(),
            self.event_loop.clone(),
            None,
            "_run",
            move |py| PyTuple::new(py, [Bound::new(py, stream)?]),
        );
        tokio::spawn(async move {
            let reason = tokio::select! {
                () = cancel.cancelled() => return,
                r = call => match r {
                    Ok(_) => "the world provider returned".to_owned(),
                    Err(e) => format!("the world provider failed: {e}"),
                },
            };
            let _ = events_tx.send(WorldEvent::Closed { reason }).await;
        });
        Box::pin(async move {
            Ok(WorldConnection {
                actions,
                control,
                events,
            })
        })
    }
}

async fn apply_control(mut rx: mpsc::Receiver<WorldControl>, state: Arc<Mutex<State>>) {
    while let Some(c) = rx.recv().await {
        let mut s = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match c {
            WorldControl::Reset { episode, setup } => {
                *s = State {
                    episode,
                    seq: 0,
                    setup,
                    paused: false,
                    started: Instant::now(),
                };
            }
            WorldControl::Pause => s.paused = true,
            WorldControl::Resume => s.paused = false,
        }
    }
}

/// The session's end of a Python world: read inputs, push frames.
#[pyclass(name = "WorldStream", module = "semafore._native", frozen)]
pub struct PyWorldStream {
    state: Arc<Mutex<State>>,
    actions: watch::Receiver<Option<WorldAction>>,
    events: mpsc::Sender<WorldEvent>,
}

impl PyWorldStream {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[pymethods]
impl PyWorldStream {
    #[getter]
    fn episode(&self) -> u64 {
        self.state().episode
    }

    #[getter]
    fn paused(&self) -> bool {
        self.state().paused
    }

    /// `(prompt, seed)` the current episode started from.
    #[getter]
    fn setup(&self) -> (Option<String>, Option<u64>) {
        let s = self.state();
        (s.setup.prompt.clone(), s.setup.seed)
    }

    /// The newest action as `(action_seq, value_json)`, or `None` before the first.
    #[getter]
    fn action(&self) -> Option<(u64, String)> {
        self.actions
            .borrow()
            .as_ref()
            .map(|a| (a.seq, a.value.to_string()))
    }

    /// Whether the session has ended; the provider should return.
    #[getter]
    fn closed(&self) -> bool {
        self.events.is_closed()
    }

    /// Pushes one frame of the current episode. `action_seq` is the action it reflects
    /// (default: the newest); `pts_ms` defaults to the time since the episode began. Never
    /// waits: when the runtime is behind the frame is dropped. Returns `False` once the session
    /// has ended.
    #[pyo3(signature = (payload, action_seq=None, pts_ms=None))]
    fn frame(&self, payload: &[u8], action_seq: Option<u64>, pts_ms: Option<u64>) -> bool {
        let newest = self.actions.borrow().as_ref().map(|a| a.seq);
        let frame = {
            let mut s = self.state();
            s.seq += 1;
            let elapsed = u64::try_from(s.started.elapsed().as_millis()).unwrap_or(u64::MAX);
            WorldFrame {
                episode: s.episode,
                seq: s.seq,
                action_seq: action_seq.or(newest),
                pts_ms: pts_ms.unwrap_or(elapsed),
                payload: Arc::from(payload),
            }
        };
        !matches!(
            self.events.try_send(WorldEvent::Frame(frame)),
            Err(mpsc::error::TrySendError::Closed(_))
        )
    }

    /// Reports that the current episode failed; a reset may start another.
    fn fail(&self, reason: String) -> bool {
        let episode = self.state().episode;
        self.events
            .try_send(WorldEvent::Failed { episode, reason })
            .is_ok()
    }
}
