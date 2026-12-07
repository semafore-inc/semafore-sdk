//! The world stream (`world.stream`): the reducer owns its episode and state and checks every
//! client command; the runtime runs the model and sends frames without the reducer.
//!
//! Episodes start at 1 when the session starts. A `reset` advances the episode before the
//! runtime is told, so frames of the older episode are fenced as soon as it is accepted.
//! Actions are latest-wins and must increase `action_seq`.

use super::{Effect, SessionReducer};
use semafore_protocol::{
    ErrorCode, RetryScope, ServerMessage, WorldAction, WorldControl, WorldState, WorldStatus,
};
use serde_json::{Value, json};

/// The reducer's view of the world stream.
#[derive(Clone, Debug)]
pub(super) struct World {
    pub(super) episode: u64,
    pub(super) state: WorldState,
    pub(super) last_action: u64,
}

impl World {
    pub(super) fn new() -> Self {
        Self {
            episode: 1,
            state: WorldState::Running,
            last_action: 0,
        }
    }
}

impl SessionReducer {
    /// Episode and state of the world stream, when the session has one.
    pub fn world_state(&self) -> Option<(u64, WorldState)> {
        self.world.as_ref().map(|w| (w.episode, w.state))
    }

    fn world_refused(&mut self, status: &str, message: &str) -> Value {
        self.error(ErrorCode::InvalidWorldCommand, message, RetryScope::None);
        json!({"status": status})
    }

    fn world_status(&mut self, reason: Option<String>) {
        if let Some(w) = &self.world {
            let status = WorldStatus {
                episode: w.episode,
                state: w.state,
                reason,
            };
            self.send(ServerMessage::WorldStatus(status));
        }
    }

    /// Announces episode 1 after the first welcome.
    pub(super) fn world_started(&mut self) {
        self.world_status(None);
    }

    pub(super) fn on_world_action(&mut self, action: WorldAction) -> Value {
        let Some(w) = &mut self.world else {
            return self.world_refused("not_negotiated", "world.stream was not negotiated");
        };
        if w.state == WorldState::Closed {
            return self.world_refused("closed", "the world model has closed");
        }
        if action.action_seq <= w.last_action {
            let message = format!(
                "action_seq {} does not increase on {}",
                action.action_seq, w.last_action
            );
            return self.world_refused("stale", &message);
        }
        w.last_action = action.action_seq;
        self.out.push(Effect::WorldAction {
            seq: action.action_seq,
            value: action.value,
        });
        json!({"status": "received"})
    }

    pub(super) fn on_world_control(&mut self, control: WorldControl) -> Value {
        let Some(format) = self.cfg.world.clone() else {
            return self.world_refused("not_negotiated", "world.stream was not negotiated");
        };
        let Some(w) = &mut self.world else {
            return self.world_refused("not_negotiated", "world.stream was not negotiated");
        };
        if w.state == WorldState::Closed {
            return self.world_refused("closed", "the world model has closed");
        }
        let caps = &format.capabilities;
        match control {
            WorldControl::Reset { prompt, seed } => {
                if !caps.reset {
                    return self.world_refused("unsupported", "this world model cannot reset");
                }
                if prompt.is_some() && !caps.text_prompt {
                    return self.world_refused("unsupported", "this world model takes no prompt");
                }
                w.episode += 1;
                w.state = WorldState::Running;
                let episode = w.episode;
                self.world_status(None);
                self.out.push(Effect::WorldReset {
                    episode,
                    prompt,
                    seed,
                });
                json!({"status": "reset", "episode": episode})
            }
            WorldControl::Pause => {
                if w.state != WorldState::Running {
                    return json!({"status": "noop"});
                }
                w.state = WorldState::Paused;
                self.world_status(None);
                self.out.push(Effect::WorldPause { paused: true });
                json!({"status": "paused"})
            }
            WorldControl::Resume => {
                if w.state != WorldState::Paused {
                    return json!({"status": "noop"});
                }
                w.state = WorldState::Running;
                self.world_status(None);
                self.out.push(Effect::WorldPause { paused: false });
                json!({"status": "running"})
            }
        }
    }

    /// The model reported that `episode` failed. Ignored for an older episode.
    pub(super) fn on_world_failed(&mut self, episode: u64, reason: String) {
        let Some(w) = &mut self.world else { return };
        if w.episode != episode || matches!(w.state, WorldState::Failed | WorldState::Closed) {
            return;
        }
        w.state = WorldState::Failed;
        self.world_status(Some(reason));
    }

    /// The model is gone for the rest of the session.
    pub(super) fn on_world_closed(&mut self, reason: String) {
        let Some(w) = &mut self.world else { return };
        if w.state == WorldState::Closed {
            return;
        }
        w.state = WorldState::Closed;
        self.world_status(Some(reason));
    }
}
