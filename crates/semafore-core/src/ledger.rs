//! Attachment fencing and command dedupe (Plan 29 D2).
//!
//! Order matters: a frame is checked against the current attachment *before* its command ID
//! is looked up, so a stale attachment can never read or consume another attachment's outcome.

use semafore_protocol::{CommandWindow, ErrorCode};
use std::collections::HashMap;

/// Refuses writes from attachments older than the current one.
#[derive(Clone, Debug)]
pub struct AttachmentGate {
    epoch: u64,
}

impl AttachmentGate {
    pub fn new(epoch: u64) -> Self {
        Self { epoch }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Accepts only the current epoch.
    pub fn check(&self, epoch: u64) -> Result<(), ErrorCode> {
        if epoch == self.epoch {
            Ok(())
        } else {
            Err(ErrorCode::StaleAttachment)
        }
    }

    /// A newer attachment takes over; older epochs are fenced from now on.
    pub fn advance(&mut self, epoch: u64) -> bool {
        if epoch > self.epoch {
            self.epoch = epoch;
            true
        } else {
            false
        }
    }
}

/// Result of presenting a command to the ledger.
#[derive(Clone, Debug, PartialEq)]
pub enum LedgerOutcome {
    /// First time this ID is seen in the window; process it and then call [`CommandLedger::complete`].
    New,
    /// Same ID and body as before; return the recorded outcome without repeating work.
    Duplicate(serde_json::Value),
    Refused(ErrorCode),
}

#[derive(Clone, Debug)]
struct Record {
    body: serde_json::Value,
    outcome: Option<serde_json::Value>,
}

/// Command window with a bounded set of distinct IDs and an expiry.
#[derive(Clone, Debug)]
pub struct CommandLedger {
    window_id: String,
    expires_at_ms: u64,
    max_commands: usize,
    records: HashMap<String, Record>,
}

impl CommandLedger {
    pub fn new(
        window_id: impl Into<String>,
        now_ms: u64,
        ttl_ms: u64,
        max_commands: usize,
    ) -> Self {
        Self {
            window_id: window_id.into(),
            expires_at_ms: now_ms.saturating_add(ttl_ms),
            max_commands,
            records: HashMap::new(),
        }
    }

    pub fn window(&self, now_ms: u64) -> CommandWindow {
        CommandWindow {
            id: self.window_id.clone(),
            expires_in_ms: self.expires_at_ms.saturating_sub(now_ms),
            max_commands: u32::try_from(self.max_commands).unwrap_or(u32::MAX),
        }
    }

    /// Presents a command. `body` is the canonical command body (type and payload).
    pub fn begin(
        &mut self,
        window: &str,
        command_id: &str,
        body: &serde_json::Value,
        now_ms: u64,
    ) -> LedgerOutcome {
        if window != self.window_id || now_ms >= self.expires_at_ms {
            return LedgerOutcome::Refused(ErrorCode::CommandExpired);
        }
        if let Some(rec) = self.records.get(command_id) {
            if &rec.body != body {
                return LedgerOutcome::Refused(ErrorCode::CommandConflict);
            }
            return match &rec.outcome {
                Some(outcome) => LedgerOutcome::Duplicate(outcome.clone()),
                // Commands are processed synchronously by the reducer, so an in-flight
                // record cannot be observed; treat it as a conflict to stay safe.
                None => LedgerOutcome::Refused(ErrorCode::CommandConflict),
            };
        }
        if self.records.len() >= self.max_commands {
            return LedgerOutcome::Refused(ErrorCode::CommandWindowFull);
        }
        self.records.insert(
            command_id.to_owned(),
            Record {
                body: body.clone(),
                outcome: None,
            },
        );
        LedgerOutcome::New
    }

    /// Records the outcome returned for later duplicates.
    pub fn complete(&mut self, command_id: &str, outcome: serde_json::Value) {
        if let Some(rec) = self.records.get_mut(command_id) {
            rec.outcome = Some(outcome);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn duplicate_returns_original_outcome_and_changed_body_conflicts() {
        let mut l = CommandLedger::new("cw_1", 0, 1_000, 8);
        let body = json!({"type": "interaction.interrupt", "payload": {"generation": 1}});
        assert_eq!(l.begin("cw_1", "c1", &body, 0), LedgerOutcome::New);
        l.complete("c1", json!({"status": "applied"}));
        assert_eq!(
            l.begin("cw_1", "c1", &body, 10),
            LedgerOutcome::Duplicate(json!({"status": "applied"}))
        );
        let changed = json!({"type": "interaction.interrupt", "payload": {"generation": 2}});
        assert_eq!(
            l.begin("cw_1", "c1", &changed, 10),
            LedgerOutcome::Refused(ErrorCode::CommandConflict)
        );
    }

    #[test]
    fn expired_or_foreign_window_is_refused() {
        let mut l = CommandLedger::new("cw_1", 0, 100, 8);
        let body = json!({});
        assert_eq!(
            l.begin("cw_1", "c1", &body, 100),
            LedgerOutcome::Refused(ErrorCode::CommandExpired)
        );
        assert_eq!(
            l.begin("cw_0", "c1", &body, 0),
            LedgerOutcome::Refused(ErrorCode::CommandExpired)
        );
    }

    #[test]
    fn window_is_bounded() {
        let mut l = CommandLedger::new("cw", 0, 100, 1);
        assert_eq!(l.begin("cw", "a", &json!(1), 0), LedgerOutcome::New);
        assert_eq!(
            l.begin("cw", "b", &json!(1), 0),
            LedgerOutcome::Refused(ErrorCode::CommandWindowFull)
        );
    }

    #[test]
    fn gate_refuses_old_epochs() {
        let mut g = AttachmentGate::new(1);
        assert!(g.check(1).is_ok());
        assert!(g.advance(2));
        assert_eq!(g.check(1), Err(ErrorCode::StaleAttachment));
        assert!(!g.advance(1));
    }
}
