//! Durable actions with external effects (Plan 29 D4).
//!
//! A model proposes an action; the runtime validates its arguments, writes an immutable
//! proposal and either authorizes it under an explicit scoped policy or waits for a one-use
//! decision signed by the customer backend ([`decision`]). Dispatch atomically claims the
//! action in the [`store`] before the external call, so an action runs at most once from this
//! runtime's side; the [`engine`] then records a definite outcome, or `unknown` when the
//! provider's reply was lost and nothing authoritative says what happened.
//!
//! ```text
//! proposed -> awaiting_confirmation -> authorized
//! proposed -> authorized (explicit scoped policy)
//! proposed, awaiting_confirmation or authorized -> cancelled
//! authorized -> executing -> succeeded | failed | unknown
//! unknown -> succeeded | failed (authoritative reconciliation)
//! ```
//!
//! Every function takes the time as milliseconds since the Unix epoch, so tests and replays
//! are deterministic.

pub mod backend;
pub mod canonical;
pub mod conformance;
pub mod decision;
pub mod doc;
pub mod docstore;
pub mod engine;
pub mod fake;
#[cfg(feature = "postgres")]
pub mod postgres;
pub mod sqlite;
pub mod store;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub use backend::{MemoryBackend, Saved, StoreBackend, Stored, Summary};
pub use canonical::{canonical_json, digest};
pub use decision::{Decision, DecisionError, DecisionVerifier, Verdict};
pub use docstore::DocStore;
pub use engine::{
    Dispatch, EffectError, EffectOutcome, EffectRequest, Engine, Executor, Idempotency, Readback,
};
#[cfg(feature = "postgres")]
pub use postgres::{PgTls, PostgresStore};
pub use store::{ActionStore, Claim, SqliteStore, StoreError, Transition};

/// Where an action's authority comes from: the tenant, the app and its serving revision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scope {
    pub tenant: String,
    pub app: String,
    pub revision: String,
}

/// How a proposal becomes authorized.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Policy {
    /// Wait for a decision signed by the customer backend.
    Confirm,
    /// Authorized at once by an explicit, narrowly scoped policy.
    Permit { policy_version: String },
}

/// The life of an action (see the crate docs for the allowed moves).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionState {
    Proposed,
    AwaitingConfirmation,
    Authorized,
    Cancelled,
    Executing,
    Succeeded,
    Failed,
    Unknown,
}

impl ActionState {
    /// Wire and storage name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::AwaitingConfirmation => "awaiting_confirmation",
            Self::Authorized => "authorized",
            Self::Cancelled => "cancelled",
            Self::Executing => "executing",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Unknown => "unknown",
        }
    }

    /// Parses a storage name.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "proposed" => Self::Proposed,
            "awaiting_confirmation" => Self::AwaitingConfirmation,
            "authorized" => Self::Authorized,
            "cancelled" => Self::Cancelled,
            "executing" => Self::Executing,
            "succeeded" => Self::Succeeded,
            "failed" => Self::Failed,
            "unknown" => Self::Unknown,
            _ => return None,
        })
    }

    /// Not yet claimed: dispatch can still be fenced.
    pub fn before_claim(self) -> bool {
        matches!(
            self,
            Self::Proposed | Self::AwaitingConfirmation | Self::Authorized
        )
    }

    /// No further change is possible.
    pub fn is_final(self) -> bool {
        matches!(self, Self::Cancelled | Self::Succeeded | Self::Failed)
    }
}

/// What the model asked for, validated and fixed at proposal time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Proposal {
    pub proposal_id: String,
    pub action_id: String,
    pub session_id: String,
    pub scope: Scope,
    /// Registered action name and schema version.
    pub name: String,
    pub schema_version: u32,
    /// Canonical arguments (see [`canonical_json`]); [`Proposal::digest`] covers them.
    pub arguments: Value,
    /// `sha256:<hex>` of the canonical arguments.
    pub digest: String,
    /// Versions of the context keys the proposal read. A newer version of any of them before
    /// the claim cancels the action (`intent_changed`).
    pub dependency_versions: BTreeMap<String, u64>,
    /// Output generation that proposed it.
    pub generation: u64,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
}

/// How an authorized action got its authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Authorization {
    Policy {
        policy_version: String,
    },
    Decision {
        decision_id: String,
        principal: String,
        policy_version: String,
    },
}

/// An action as stored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionRecord {
    pub proposal: Proposal,
    pub state: ActionState,
    /// Why it was cancelled or failed, or why its outcome is unknown.
    pub reason: Option<String>,
    /// Safe result on success.
    pub result: Option<Value>,
    pub authorization: Option<Authorization>,
    /// Durable key bound to the tenant, the action and its canonical request; the provider
    /// receives it on every attempt.
    pub effect_key: String,
    pub attempts: u32,
    pub first_attempt_at_ms: Option<u64>,
    /// The provider's own reference for the effect, when it gave one.
    pub provider_ref: Option<String>,
    /// Who must settle an `unknown` outcome.
    pub reconciliation_owner: Option<String>,
    /// A revocation that arrived after the claim, so the effect may still have happened.
    pub revoke_requested: bool,
    pub updated_at_ms: u64,
}

/// Builds a proposal: canonicalizes the arguments and computes their digest.
#[allow(clippy::too_many_arguments)]
pub fn propose(
    proposal_id: impl Into<String>,
    action_id: impl Into<String>,
    session_id: impl Into<String>,
    scope: Scope,
    name: impl Into<String>,
    schema_version: u32,
    arguments: &Value,
    dependency_versions: BTreeMap<String, u64>,
    generation: u64,
    now_ms: u64,
    ttl_ms: u64,
) -> Proposal {
    let canonical = canonical::canonicalize(arguments);
    Proposal {
        proposal_id: proposal_id.into(),
        action_id: action_id.into(),
        session_id: session_id.into(),
        scope,
        name: name.into(),
        schema_version,
        digest: digest(&canonical),
        arguments: canonical,
        dependency_versions,
        generation,
        created_at_ms: now_ms,
        expires_at_ms: now_ms.saturating_add(ttl_ms),
    }
}

/// The durable effect key: scoped to the tenant and the action, bound to the request digest.
pub fn effect_key(proposal: &Proposal) -> String {
    let material = format!(
        "{}\n{}\n{}",
        proposal.scope.tenant, proposal.action_id, proposal.digest
    );
    let d = digest(&Value::String(material));
    format!("sfx_{}", &d["sha256:".len()..])
}
