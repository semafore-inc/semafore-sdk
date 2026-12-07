//! Continuity across transports: bounded replay of reliable events, resident detach and
//! reattach (Plan 29 D2, ADR-077).
//!
//! Every reliable event except `runtime.welcome` is kept, up to `replay_events`, so a client
//! that reattaches can ask for what it missed with `runtime.replay {after_server_seq}`.
//! Replayed frames keep their original `server_seq` and carry the current attachment epoch.
//! If the cursor is older than what is retained (or ahead of what was sent), the runtime says
//! `replay_unavailable` and sends a snapshot whose `through_server_seq` is the new cursor.
//! Media and client commands are never replayed.

use super::{Effect, SessionReducer};
use crate::task::Survives;
use semafore_protocol::{
    ErrorCode, InvalidationReason, RetryScope, RuntimeSnapshot, RuntimeWelcome, ServerFrame,
    ServerMessage, TaskState,
};
use serde_json::{Value, json};

impl SessionReducer {
    /// Sends `runtime.welcome` for the current attachment.
    pub(super) fn send_welcome(&mut self, now_ms: u64) {
        let msg = ServerMessage::RuntimeWelcome(RuntimeWelcome {
            version: self.cfg.version.clone(),
            features: self.cfg.features.clone(),
            revision: self.cfg.revision.clone(),
            limits: self.cfg.limits.clone(),
            command_window: self.ledger.window(now_ms),
            audio_output: self.audio_output.clone(),
            world: self
                .world
                .as_ref()
                .and(self.cfg.world.clone().map(Box::new)),
        });
        self.send(msg);
    }

    /// Keeps a sent frame for replay, evicting the oldest beyond the bound.
    pub(super) fn retain(&mut self, frame: ServerFrame) {
        if matches!(frame.body, ServerMessage::RuntimeWelcome(_)) {
            return;
        }
        self.retained.push_back(frame);
        while self.retained.len() > self.cfg.replay_events {
            if let Some(old) = self.retained.pop_front() {
                self.evicted_through = old.server_seq;
            }
        }
    }

    pub(super) fn on_replay(&mut self, after: u64) -> Value {
        let through = self.server_seq;
        if self.cfg.replay_events == 0 || after > through || after < self.evicted_through {
            let message = if self.cfg.replay_events == 0 {
                "this runtime does not retain events for replay"
            } else {
                "events after this cursor are not retained; resume from the snapshot"
            };
            self.error(
                ErrorCode::ReplayUnavailable,
                message,
                RetryScope::ReadStatus,
            );
            self.send_snapshot();
            return json!({"status": "replay_unavailable", "through_server_seq": self.server_seq});
        }
        let epoch = self.gate.epoch();
        let missed: Vec<ServerFrame> = self
            .retained
            .iter()
            .filter(|f| f.server_seq > after)
            .cloned()
            .collect();
        let count = missed.len();
        for mut frame in missed {
            frame.attachment_epoch = epoch;
            self.out.push(Effect::Send(frame));
        }
        json!({"status": "replayed", "count": count, "through_server_seq": through})
    }

    fn send_snapshot(&mut self) {
        let snapshot = RuntimeSnapshot {
            through_server_seq: self.server_seq + 1,
            context_version: self.context.seq(),
            output_generation: self.generation,
            tasks: self.tasks.values().map(|t| t.status()).collect(),
            actions: self.actions.values().cloned().collect(),
        };
        self.send(ServerMessage::RuntimeSnapshot(snapshot));
    }

    /// The transport is gone. Nobody hears output, so it is invalidated; tasks that do not
    /// survive detach are cancelled. Durable actions are not touched: their store reconciles.
    pub(super) fn on_detach(&mut self) {
        if self.detached {
            return;
        }
        self.detached = true;
        self.advance_generation(Some(InvalidationReason::Detached));
        let doomed: Vec<_> = self
            .tasks
            .values()
            .filter(|t| t.survives != Survives::Detach)
            .filter(|t| matches!(t.state, TaskState::Queued | TaskState::Running))
            .map(|t| t.id)
            .collect();
        for id in doomed {
            self.cancel_task(id, "detached");
        }
    }

    /// A newer attachment takes over: older epochs are fenced and the new one is welcomed.
    pub(super) fn on_attach(&mut self, now_ms: u64, epoch: u64) {
        if !self.gate.advance(epoch) {
            self.error(
                ErrorCode::StaleAttachment,
                "attachment epoch is not newer",
                RetryScope::AfterReattach,
            );
            return;
        }
        self.detached = false;
        self.send_welcome(now_ms);
    }

    /// The last `server_seq` sent.
    pub fn server_seq(&self) -> u64 {
        self.server_seq
    }

    /// Whether the transport is detached.
    pub fn is_detached(&self) -> bool {
        self.detached
    }
}
