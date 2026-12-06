//! The durable action store: one authority for proposals, decisions, claims and outcomes.
//!
//! [`ActionStore`] is the interface the runtime uses. The implementation is
//! [`DocStore`](crate::DocStore): every D4 rule over one document per session, on any
//! [`StoreBackend`](crate::backend::StoreBackend) (SQLite, PostgreSQL, or an adapter). Changes
//! to a session apply one after another, so an action is claimed once, a decision is
//! consumed once, and a session end or intent change lands either before a claim (cancelling
//! it) or after it. Any storage error is [`StoreError::Unavailable`] and dispatch fails closed.

use crate::decision::Decision;
use crate::{ActionRecord, Policy, Proposal};
use serde_json::Value;

pub use crate::sqlite::SqliteStore;

/// Why a change was refused or could not be made.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum StoreError {
    #[error("no such action")]
    NotFound,
    /// The change does not apply to the action as stored. `record` is its current state.
    #[error("{code}")]
    Refused {
        code: &'static str,
        record: Option<Box<ActionRecord>>,
    },
    /// The store could not be read or written; nothing was dispatched.
    #[error("action store unavailable: {0}")]
    Unavailable(String),
}

impl StoreError {
    /// The stable code: `not_found`, `store_unavailable`, or the refusal's code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::NotFound => "not_found",
            Self::Refused { code, .. } => code,
            Self::Unavailable(_) => "store_unavailable",
        }
    }
}

/// A change that was applied, or found already applied (`duplicate`: same request again).
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub record: ActionRecord,
    pub duplicate: bool,
}

/// A successful claim: the action is `executing` and may be dispatched.
#[derive(Clone, Debug, PartialEq)]
pub struct Claim {
    pub record: ActionRecord,
}

/// A definite or unresolved result to record.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Succeeded {
        result: Value,
        provider_ref: Option<String>,
    },
    /// The effect definitely did not happen or was rejected.
    Failed { reason: String },
    /// Nothing authoritative says what happened.
    Unknown {
        reason: String,
        reconciliation_owner: String,
    },
}

/// Storage for durable actions, as the runtime uses it. [`DocStore`](crate::DocStore)
/// implements it over any backend.
pub trait ActionStore: Send + Sync {
    /// Records the runtime that owns `session_id` and returns its owner epoch. A later owner
    /// fences earlier ones: their claims are refused with `not_owner`.
    fn take_ownership(&self, session_id: &str, owner: &str, now_ms: u64)
    -> Result<u64, StoreError>;
    /// Writes a proposal. Under [`Policy::Permit`] it is authorized at once. Repeating the same
    /// proposal returns it as a duplicate; a different body under the same ID is refused.
    fn insert(
        &self,
        proposal: &Proposal,
        policy: &Policy,
        now_ms: u64,
    ) -> Result<Transition, StoreError>;
    /// Applies a verified decision: binds it to the stored proposal and consumes it once.
    fn decide(&self, decision: &Decision, now_ms: u64) -> Result<Transition, StoreError>;
    /// Atomically checks intent, owner, session, expiry and authorization, then marks the
    /// action `executing` before any external call.
    fn claim(&self, action_id: &str, owner: &str, now_ms: u64) -> Result<Claim, StoreError>;
    /// Counts another attempt with the same effect key.
    fn record_attempt(&self, action_id: &str, now_ms: u64) -> Result<ActionRecord, StoreError>;
    /// Records an outcome for an `executing` or `unknown` action.
    fn finish(
        &self,
        action_id: &str,
        outcome: &Outcome,
        now_ms: u64,
    ) -> Result<Transition, StoreError>;
    /// Cancels before the claim. After it, records the revocation and refuses with
    /// `already_claimed`: the effect may have happened.
    fn cancel(&self, action_id: &str, reason: &str, now_ms: u64) -> Result<Transition, StoreError>;
    /// Ends the session: cancels every unclaimed action and fences future claims. Claimed
    /// actions keep reconciling. Repeating it changes nothing.
    fn end_session(
        &self,
        session_id: &str,
        reason: &str,
        now_ms: u64,
    ) -> Result<Vec<ActionRecord>, StoreError>;
    /// A context key the session's proposals may depend on reached `version`: cancels unclaimed
    /// actions that read an older one.
    fn bump_intent(
        &self,
        session_id: &str,
        key: &str,
        version: u64,
        now_ms: u64,
    ) -> Result<Vec<ActionRecord>, StoreError>;
    /// Cancels unclaimed actions past their expiry.
    fn expire(&self, now_ms: u64) -> Result<Vec<ActionRecord>, StoreError>;
    fn get(&self, action_id: &str) -> Result<Option<ActionRecord>, StoreError>;
    fn by_proposal(&self, proposal_id: &str) -> Result<Option<ActionRecord>, StoreError>;
    fn session_actions(&self, session_id: &str) -> Result<Vec<ActionRecord>, StoreError>;
    /// Actions whose outcome is not settled (`executing` or `unknown`), oldest first.
    fn unresolved(&self, tenant: &str) -> Result<Vec<ActionRecord>, StoreError>;
}
