//! Task state machine (Plan 29 D3).
//!
//! ```text
//! queued -> running -> completed -> accepted | obsolete | expired
//! running -> failed | obsolete | expired
//! queued or running -> cancelling -> cancelled
//! ```

use crate::context::Dep;
use semafore_protocol::{TaskState, TaskStatus};
use serde::{Deserialize, Serialize};

pub type TaskId = u64;

/// Wire form of a task ID.
pub fn task_wire_id(id: TaskId) -> String {
    format!("task_{id}")
}

/// Parses a wire task ID produced by [`task_wire_id`].
pub fn parse_task_id(s: &str) -> Option<TaskId> {
    s.strip_prefix("task_")?.parse().ok()
}

/// Scheduling lane. Lanes order queue service and concurrency permits, not CPU time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lane {
    Control,
    Responsive,
    Perception,
    Background,
}

/// Which events a task outlives. Tasks are never children of a generation scope: a task that
/// outlives an interrupt is checked against its dependencies at commit instead of cancelled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Survives {
    /// Cancelled when its originating turn is interrupted or superseded.
    #[default]
    Turn,
    /// Outlives interrupts and new turns; its result is still dependency-checked.
    Interrupt,
    /// Also outlives transport detach (resident reattach, S3).
    Detach,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid task transition {from:?} -> {to:?}")]
pub struct InvalidTransition {
    pub from: TaskState,
    pub to: TaskState,
}

/// Checks a transition against the D3 state machine.
pub fn check_transition(from: TaskState, to: TaskState) -> Result<(), InvalidTransition> {
    use TaskState::*;
    let ok = matches!(
        (from, to),
        (Queued, Running)
            | (Running, Completed)
            | (Completed, Accepted | Obsolete | Expired)
            | (Running, Failed | Obsolete | Expired)
            | (Queued | Running, Cancelling)
            | (Cancelling, Cancelled)
    );
    if ok {
        Ok(())
    } else {
        Err(InvalidTransition { from, to })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TaskRecord {
    pub id: TaskId,
    pub name: String,
    pub deps: Vec<Dep>,
    pub origin_generation: u64,
    /// Absolute deadline on the session clock, in milliseconds.
    pub deadline_ms: Option<u64>,
    pub lane: Lane,
    pub survives: Survives,
    pub state: TaskState,
    pub reason: Option<String>,
}

impl TaskRecord {
    pub fn transition(&mut self, to: TaskState) -> Result<(), InvalidTransition> {
        check_transition(self.state, to)?;
        self.state = to;
        Ok(())
    }

    pub fn depends_on(&self, key: &str) -> bool {
        self.deps.iter().any(|d| d.key == key)
    }

    pub fn status(&self) -> TaskStatus {
        TaskStatus {
            task_id: task_wire_id(self.id),
            name: self.name.clone(),
            state: self.state,
            origin_generation: self.origin_generation,
            deps: self.deps.iter().map(Into::into).collect(),
            reason: self.reason.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use TaskState::*;

    #[test]
    fn d3_transitions() {
        assert!(check_transition(Queued, Running).is_ok());
        assert!(check_transition(Completed, Accepted).is_ok());
        assert!(check_transition(Running, Obsolete).is_ok());
        assert!(check_transition(Queued, Cancelling).is_ok());
        assert!(check_transition(Cancelling, Cancelled).is_ok());

        assert!(check_transition(Queued, Accepted).is_err());
        assert!(check_transition(Accepted, Running).is_err());
        assert!(check_transition(Cancelled, Running).is_err());
        assert!(check_transition(Queued, Obsolete).is_err());
    }

    #[test]
    fn wire_ids_round_trip() {
        assert_eq!(parse_task_id(&task_wire_id(17)), Some(17));
        assert_eq!(parse_task_id("cmd_1"), None);
    }
}
