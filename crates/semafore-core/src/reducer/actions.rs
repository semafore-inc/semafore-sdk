//! Durable actions in the session (`action.proposal`).
//!
//! The action store, not the reducer, is the authority on an action's state; the reducer
//! only orders what the driver reports into the reliable event stream, records the latest
//! status for snapshots, and writes it to the context as `action.<action_id>` so agent code
//! and later prompts see it. Effect status and conversation delivery stay separate: an
//! interrupt fences output, never an action's reconciliation.

use super::{Effect, SessionReducer};
use semafore_protocol::{ActionProposed, ActionStatus, ErrorCode, RetryScope, ServerMessage};
use serde_json::{Value, json};

impl SessionReducer {
    pub(super) fn on_decide(&mut self, token: String) -> Value {
        if !self.actions_enabled {
            self.error(
                ErrorCode::InvalidDecision,
                "action.proposal was not negotiated",
                RetryScope::None,
            );
            return json!({"status": "not_negotiated"});
        }
        self.out.push(Effect::Decide { token });
        json!({"status": "received"})
    }

    pub(super) fn on_action_proposed(&mut self, proposed: ActionProposed) {
        if self.actions_enabled {
            self.send(ServerMessage::ActionProposed(proposed));
        }
    }

    pub(super) fn on_action_status(&mut self, status: ActionStatus) {
        let key = format!("action.{}", status.action_id);
        let value = serde_json::to_value(&status).unwrap_or(Value::Null);
        self.actions
            .insert(status.action_id.clone(), status.clone());
        if self.actions_enabled {
            self.send(ServerMessage::ActionStatus(status));
        }
        self.commit(key, value);
    }

    /// Latest status of each action this session proposed.
    pub fn actions(&self) -> impl Iterator<Item = &ActionStatus> {
        self.actions.values()
    }
}
