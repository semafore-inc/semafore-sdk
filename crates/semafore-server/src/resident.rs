//! Resident sessions behind the Semafore gateway (ADR-077): the private lifecycle endpoint
//! and the hand-over of a live session from one data socket to the next.
//!
//! The gateway calls `POST /_semaphore/resident/v1` through worker ingress before it dials
//! the data socket: `start` (epoch 1) or `reattach` (the next epoch). The data socket then
//! arrives with `X-Semaphore-Resident-Session` / `-Attachment` naming that attachment. When the
//! client's transport is lost the socket closes and the session is *parked*: its driver keeps
//! running (tasks that survive detach, durable actions) while a drain task consumes its
//! frames, which stay retained for `runtime.replay`. `detach` confirms only after the old
//! socket has stopped writing; then the session is detached (output invalidated) and held
//! for the grace period. `reattach` admits the next epoch, whose socket takes the session
//! back and is welcomed at the new epoch. `end` (which may repeat) closes it. Without a
//! detach or end, a parked or unclaimed session ends after the grace period.
//!
//! A data socket whose session was never started here is an ordinary session that ends with
//! its socket. Gateway playback accounting (ADR-079) is refused: Semafore clients
//! acknowledge playback inside the protocol (`playback.ack`).

use crate::driver::Session;
use axum::http::StatusCode;
use semafore_core::reducer::Event;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

/// The private lifecycle path (ADR-077).
pub const RESIDENT_CONTROL_PATH: &str = "/_semaphore/resident/v1";
/// How long a lost or detached session is held for reattach.
pub const RESIDENT_GRACE: Duration = Duration::from_secs(30);
/// How long `detach` waits for the old socket to stop writing (the gateway allows 2 s).
const DETACH_WAIT: Duration = Duration::from_millis(1_500);
const DETACH_POLL: Duration = Duration::from_millis(10);
/// Ended session IDs remembered so a repeated `end` is still confirmed.
const TOMBSTONES: usize = 1024;

/// A lifecycle command, echoed as the receipt once applied.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidentCommand {
    pub action: String,
    pub session_id: String,
    pub attachment_epoch: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playback: Option<Value>,
}

/// Why a command was not applied: the HTTP status and a short reason.
pub type Refusal = (StatusCode, &'static str);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Attached,
    Detached,
    Ended,
}

/// Transport settings a session was negotiated with, reused by every later socket.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub control_limit: usize,
    pub image_limit: usize,
    pub audio: bool,
    pub video: bool,
}

/// What the registry knows of a running driver.
#[derive(Clone)]
struct Live {
    events: mpsc::Sender<Event>,
    closed: CancellationToken,
    shape: Shape,
}

struct Parked {
    stop: CancellationToken,
    drain: JoinHandle<Session>,
}

struct Entry {
    epoch: u64,
    phase: Phase,
    /// A data socket holds the session now.
    socket: bool,
    live: Option<Live>,
    parked: Option<Parked>,
    /// Fires the end of a lost, detached or unclaimed session after the grace period.
    timer: Option<CancellationToken>,
}

impl Entry {
    fn new(epoch: u64) -> Self {
        Self {
            epoch,
            phase: Phase::Attached,
            socket: false,
            live: None,
            parked: None,
            timer: None,
        }
    }
}

/// How a data socket with resident headers may proceed.
pub(crate) enum Claim {
    /// No resident session by that ID: an ordinary session.
    Plain,
    /// The attachment is stale, detached, ended or already connected.
    Refused,
    /// The attachment's first socket: start the session.
    Fresh,
    /// A reattached socket takes the running session back.
    Resumed(Session, Shape),
}

/// The resident sessions of one runtime.
pub(crate) struct Residents {
    entries: Mutex<HashMap<String, Entry>>,
    ended: Mutex<VecDeque<String>>,
    grace: Duration,
    me: Weak<Residents>,
}

impl Residents {
    pub(crate) fn new(grace: Duration) -> Arc<Self> {
        Arc::new_cyclic(|me| Self {
            entries: Mutex::default(),
            ended: Mutex::default(),
            grace,
            me: me.clone(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Entry>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Applies a lifecycle command.
    pub(crate) async fn control(&self, cmd: &ResidentCommand) -> Result<(), Refusal> {
        if cmd.attachment_epoch < 1 || !crate::ws::valid_session_id(&cmd.session_id) {
            return Err((StatusCode::BAD_REQUEST, "invalid command"));
        }
        if cmd.playback.is_some() {
            return Err((
                StatusCode::UNPROCESSABLE_ENTITY,
                "gateway playback accounting is not supported; clients use playback.ack",
            ));
        }
        match cmd.action.as_str() {
            "start" => self.start(&cmd.session_id, cmd.attachment_epoch),
            "detach" => self.detach(&cmd.session_id, cmd.attachment_epoch).await,
            "reattach" => self.reattach(&cmd.session_id, cmd.attachment_epoch),
            "end" => self.end(&cmd.session_id, cmd.attachment_epoch),
            _ => Err((StatusCode::BAD_REQUEST, "unknown action")),
        }
    }

    fn start(&self, id: &str, epoch: u64) -> Result<(), Refusal> {
        if epoch != 1 {
            return Err((StatusCode::CONFLICT, "start is epoch 1"));
        }
        let mut entries = self.lock();
        if let Some(e) = entries.get(id) {
            // A retried start before any socket arrived is the same command.
            return if e.phase == Phase::Attached && e.epoch == 1 && e.live.is_none() {
                Ok(())
            } else {
                Err((StatusCode::CONFLICT, "session exists"))
            };
        }
        let mut entry = Entry::new(1);
        entry.timer = Some(self.arm(id));
        entries.insert(id.to_owned(), entry);
        Ok(())
    }

    async fn detach(&self, id: &str, epoch: u64) -> Result<(), Refusal> {
        // The old socket must stop writing first; wait for it within the gateway's timeout.
        let deadline = tokio::time::Instant::now() + DETACH_WAIT;
        loop {
            let open = {
                let entries = self.lock();
                entries
                    .get(id)
                    .filter(|e| e.epoch == epoch && e.phase == Phase::Attached)
                    .ok_or((StatusCode::CONFLICT, "not attached at this epoch"))?
                    .socket
            };
            if !open {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                return Err((StatusCode::CONFLICT, "the socket is still open"));
            }
            tokio::time::sleep(DETACH_POLL).await;
        }
        let events = {
            let mut entries = self.lock();
            let e = entries
                .get_mut(id)
                .filter(|e| e.epoch == epoch && e.phase == Phase::Attached && !e.socket)
                .ok_or((StatusCode::CONFLICT, "not attached at this epoch"))?;
            e.phase = Phase::Detached;
            if let Some(t) = e.timer.take() {
                t.cancel();
            }
            e.timer = Some(self.arm(id));
            e.live.as_ref().map(|l| l.events.clone())
        };
        if let Some(events) = events {
            // The driver may have exited already; then there is nothing to fence.
            let _ = events.send(Event::Detach).await;
        }
        Ok(())
    }

    fn reattach(&self, id: &str, epoch: u64) -> Result<(), Refusal> {
        let mut entries = self.lock();
        let e = entries
            .get_mut(id)
            .ok_or((StatusCode::GONE, "no such session"))?;
        if e.phase != Phase::Detached || epoch != e.epoch + 1 {
            return Err((StatusCode::CONFLICT, "not detached at the previous epoch"));
        }
        e.phase = Phase::Attached;
        e.epoch = epoch;
        if let Some(t) = e.timer.take() {
            t.cancel();
        }
        e.timer = Some(self.arm(id));
        Ok(())
    }

    fn end(&self, id: &str, epoch: u64) -> Result<(), Refusal> {
        let mut entries = self.lock();
        let e = entries
            .get_mut(id)
            .ok_or((StatusCode::CONFLICT, "no such session"))?;
        if e.epoch != epoch {
            return Err((StatusCode::CONFLICT, "stale attachment epoch"));
        }
        if e.phase != Phase::Ended {
            Self::finish(e);
            drop(entries);
            self.remember(id);
        }
        Ok(())
    }

    /// Ends the session in `e`: the driver stops, a parked drain finishes on its own.
    fn finish(e: &mut Entry) {
        e.phase = Phase::Ended;
        if let Some(t) = e.timer.take() {
            t.cancel();
        }
        if let Some(live) = e.live.take() {
            live.closed.cancel();
        }
        e.parked = None;
    }

    fn remember(&self, id: &str) {
        let mut ended = self
            .ended
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ended.push_back(id.to_owned());
        while ended.len() > TOMBSTONES {
            if let Some(old) = ended.pop_front() {
                let mut entries = self.lock();
                if entries.get(&old).is_some_and(|e| e.phase == Phase::Ended) {
                    entries.remove(&old);
                }
            }
        }
    }

    /// Ends `id` after the grace period unless the timer is cancelled first.
    fn arm(&self, id: &str) -> CancellationToken {
        let token = CancellationToken::new();
        let (me, id, t, grace) = (self.me.clone(), id.to_owned(), token.clone(), self.grace);
        tokio::spawn(async move {
            tokio::select! {
                () = t.cancelled() => {}
                () = tokio::time::sleep(grace) => {
                    let Some(me) = me.upgrade() else { return };
                    let ended = {
                        let mut entries = me.lock();
                        match entries.get_mut(&id) {
                            Some(e) if e.phase != Phase::Ended && !e.socket && !t.is_cancelled() => {
                                tracing::info!(session_id = %id, "resident grace expired");
                                Self::finish(e);
                                true
                            }
                            _ => false,
                        }
                    };
                    if ended {
                        me.remember(&id);
                    }
                }
            }
        });
        token
    }

    /// Decides what a data socket for `id` at `epoch` may do, and marks it connected.
    pub(crate) async fn claim(&self, id: &str, epoch: u64) -> Claim {
        let parked = {
            let mut entries = self.lock();
            let Some(e) = entries.get_mut(id) else {
                return Claim::Plain;
            };
            if e.phase != Phase::Attached || e.epoch != epoch || e.socket {
                return Claim::Refused;
            }
            e.socket = true;
            if let Some(t) = e.timer.take() {
                t.cancel();
            }
            match (e.parked.take(), &e.live) {
                (Some(p), Some(live)) => Some((p, live.shape)),
                _ => None,
            }
        };
        let Some((parked, shape)) = parked else {
            return Claim::Fresh;
        };
        parked.stop.cancel();
        match parked.drain.await {
            Ok(session) if !session.task.is_finished() => Claim::Resumed(session, shape),
            _ => {
                // The driver ended while parked: nothing to resume.
                let mut entries = self.lock();
                if let Some(e) = entries.get_mut(id) {
                    e.socket = false;
                    Self::finish(e);
                }
                drop(entries);
                self.remember(id);
                Claim::Refused
            }
        }
    }

    /// Records the driver a fresh socket started.
    pub(crate) fn started(&self, id: &str, session: &Session, shape: Shape) {
        if let Some(e) = self.lock().get_mut(id) {
            e.live = Some(Live {
                events: session.events.clone(),
                closed: session.closed(),
                shape,
            });
        }
    }

    /// The socket at `epoch` is gone. A live session is parked for detach or reattach; one
    /// that is `over`, ended, or whose attachment was superseded is closed.
    pub(crate) fn release(&self, id: &str, epoch: u64, session: Session, over: bool) {
        let mut entries = self.lock();
        let keep = !over
            && entries.get(id).is_some_and(|e| {
                e.phase == Phase::Attached && e.epoch == epoch && !session.task.is_finished()
            });
        let Some(e) = entries.get_mut(id) else {
            session.close();
            return;
        };
        e.socket = false;
        if keep {
            let stop = CancellationToken::new();
            e.parked = Some(Parked {
                stop: stop.clone(),
                drain: tokio::spawn(drain(session, stop)),
            });
            e.timer = Some(self.arm(id));
            tracing::info!(session_id = %id, epoch, "resident session parked");
            return;
        }
        session.close();
        let ended = e.phase != Phase::Ended && e.epoch == epoch;
        if ended {
            Self::finish(e);
        }
        drop(entries);
        if ended {
            self.remember(id);
        }
    }
}

/// Consumes a parked session's output until it is claimed again or ends. Reliable events
/// stay retained in the reducer for replay; audio for nobody is dropped.
async fn drain(mut session: Session, stop: CancellationToken) -> Session {
    loop {
        tokio::select! {
            biased;
            () = stop.cancelled() => break,
            f = session.frames.recv() => if f.is_none() { break },
            Some(_) = session.media_out.recv() => {}
        }
    }
    session
}
