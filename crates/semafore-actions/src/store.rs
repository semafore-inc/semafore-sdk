//! The durable action store: one authority for proposals, decisions, claims and outcomes.
//!
//! Every change is one SQLite transaction taken with `BEGIN IMMEDIATE`, so two runtimes on the
//! same database file serialize: an action is claimed once, a decision is consumed once, and a
//! session end or intent change either lands before a claim (cancelling it) or after it.
//! Any storage error is returned as [`StoreError::Unavailable`] and dispatch fails closed.

use crate::decision::{Decision, Verdict};
use crate::{ActionRecord, ActionState, Authorization, Policy, Proposal, effect_key};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use serde_json::Value;
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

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

    fn refused(code: &'static str, record: Option<ActionRecord>) -> Self {
        Self::Refused {
            code,
            record: record.map(Box::new),
        }
    }
}

impl From<rusqlite::Error> for StoreError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Unavailable(e.to_string())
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

/// Storage for durable actions. [`SqliteStore`] runs locally; a Postgres store for Semafore
/// implements the same calls with the same atomicity.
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

const SCHEMA: &str = "
PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
CREATE TABLE IF NOT EXISTS actions (
    action_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    tenant TEXT NOT NULL,
    proposal TEXT NOT NULL,
    state TEXT NOT NULL,
    reason TEXT,
    result TEXT,
    authorization TEXT,
    effect_key TEXT NOT NULL UNIQUE,
    attempts INTEGER NOT NULL DEFAULT 0,
    first_attempt_at INTEGER,
    provider_ref TEXT,
    reconciliation_owner TEXT,
    revoke_requested INTEGER NOT NULL DEFAULT 0,
    claim_owner TEXT,
    expires_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS actions_session ON actions(session_id);
CREATE INDEX IF NOT EXISTS actions_open ON actions(tenant, state);
CREATE TABLE IF NOT EXISTS decisions (
    decision_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    consumed_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    owner_epoch INTEGER NOT NULL,
    ended_at INTEGER,
    end_reason TEXT
);
CREATE TABLE IF NOT EXISTS intents (
    session_id TEXT NOT NULL,
    key TEXT NOT NULL,
    version INTEGER NOT NULL,
    PRIMARY KEY (session_id, key)
);
";

const COLUMNS: &str = "proposal, state, reason, result, authorization, effect_key, attempts, \
    first_attempt_at, provider_ref, reconciliation_owner, revoke_requested, updated_at";

/// Actions in a SQLite database file (or in memory, for tests).
pub struct SqliteStore {
    conn: Mutex<Connection>,
}

impl SqliteStore {
    /// Opens or creates the database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::init(Connection::open(path)?)
    }

    /// A private in-memory database.
    pub fn in_memory() -> Result<Self, StoreError> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self, StoreError> {
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.execute_batch(SCHEMA)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn write<T>(
        &self,
        f: impl FnOnce(&Transaction<'_>) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let mut conn = self
            .conn
            .lock()
            .map_err(|_| StoreError::Unavailable("store lock poisoned".into()))?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let out = f(&tx);
        // Refusals that changed state (an expired claim cancels the action) still commit; a
        // storage error rolls everything back (dropping the transaction rolls it back).
        if !matches!(out, Err(StoreError::Unavailable(_))) {
            tx.commit()?;
        }
        out
    }
}

fn load(tx: &Connection, column: &str, id: &str) -> Result<Option<ActionRecord>, StoreError> {
    let sql = format!("SELECT {COLUMNS} FROM actions WHERE {column} = ?1");
    Ok(tx.query_row(&sql, [id], row_to_record).optional()?)
}

fn load_many(
    tx: &Connection,
    filter: &str,
    args: &[&dyn rusqlite::ToSql],
) -> Result<Vec<ActionRecord>, StoreError> {
    let sql = format!("SELECT {COLUMNS} FROM actions WHERE {filter} ORDER BY rowid");
    let mut stmt = tx.prepare(&sql)?;
    let rows = stmt.query_map(args, row_to_record)?;
    Ok(rows.collect::<Result<_, _>>()?)
}

fn row_to_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<ActionRecord> {
    let json = |i: usize, text: Option<String>| -> rusqlite::Result<Option<Value>> {
        text.map(|t| serde_json::from_str(&t))
            .transpose()
            .map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(i, rusqlite::types::Type::Text, e.into())
            })
    };
    let proposal: String = row.get(0)?;
    let state: String = row.get(1)?;
    let authorization = json(4, row.get(4)?)?
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, e.into())
        })?;
    Ok(ActionRecord {
        proposal: serde_json::from_str(&proposal).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, e.into())
        })?,
        state: ActionState::parse(&state).ok_or_else(|| {
            rusqlite::Error::FromSqlConversionFailure(
                1,
                rusqlite::types::Type::Text,
                format!("unknown state {state}").into(),
            )
        })?,
        reason: row.get(2)?,
        result: json(3, row.get(3)?)?,
        authorization,
        effect_key: row.get(5)?,
        attempts: row.get(6)?,
        first_attempt_at_ms: row.get(7)?,
        provider_ref: row.get(8)?,
        reconciliation_owner: row.get(9)?,
        revoke_requested: row.get::<_, i64>(10)? != 0,
        updated_at_ms: row.get(11)?,
    })
}

fn set_state(
    tx: &Connection,
    action_id: &str,
    state: ActionState,
    reason: Option<&str>,
    now_ms: u64,
) -> Result<ActionRecord, StoreError> {
    tx.execute(
        "UPDATE actions SET state = ?2, reason = ?3, updated_at = ?4 WHERE action_id = ?1",
        params![action_id, state.as_str(), reason, now_ms],
    )?;
    load(tx, "action_id", action_id)?.ok_or(StoreError::NotFound)
}

fn session_ended(tx: &Connection, session_id: &str) -> Result<bool, StoreError> {
    Ok(tx
        .query_row(
            "SELECT ended_at IS NOT NULL FROM sessions WHERE session_id = ?1",
            [session_id],
            |r| r.get::<_, bool>(0),
        )
        .optional()?
        .unwrap_or(false))
}

fn intent_changed(tx: &Connection, proposal: &Proposal) -> Result<bool, StoreError> {
    for (key, version) in &proposal.dependency_versions {
        let current: Option<u64> = tx
            .query_row(
                "SELECT version FROM intents WHERE session_id = ?1 AND key = ?2",
                params![proposal.session_id, key],
                |r| r.get(0),
            )
            .optional()?;
        if current.is_some_and(|c| c > *version) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn cancel_all(
    tx: &Connection,
    records: Vec<ActionRecord>,
    reason: &str,
    now_ms: u64,
) -> Result<Vec<ActionRecord>, StoreError> {
    records
        .into_iter()
        .filter(|r| r.state.before_claim())
        .map(|r| {
            set_state(
                tx,
                &r.proposal.action_id,
                ActionState::Cancelled,
                Some(reason),
                now_ms,
            )
        })
        .collect()
}

impl ActionStore for SqliteStore {
    fn take_ownership(
        &self,
        session_id: &str,
        owner: &str,
        _now_ms: u64,
    ) -> Result<u64, StoreError> {
        self.write(|tx| {
            if session_ended(tx, session_id)? {
                return Err(StoreError::refused("session_ended", None));
            }
            tx.execute(
                "INSERT INTO sessions (session_id, owner, owner_epoch) VALUES (?1, ?2, 1)
                 ON CONFLICT(session_id) DO UPDATE SET owner = ?2,
                   owner_epoch = owner_epoch + (owner != ?2)",
                params![session_id, owner],
            )?;
            Ok(tx.query_row(
                "SELECT owner_epoch FROM sessions WHERE session_id = ?1",
                [session_id],
                |r| r.get(0),
            )?)
        })
    }

    fn insert(
        &self,
        proposal: &Proposal,
        policy: &Policy,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        self.write(|tx| {
            if let Some(existing) = load(tx, "proposal_id", &proposal.proposal_id)? {
                return if existing.proposal == *proposal {
                    Ok(Transition {
                        record: existing,
                        duplicate: true,
                    })
                } else {
                    Err(StoreError::refused("proposal_conflict", Some(existing)))
                };
            }
            if load(tx, "action_id", &proposal.action_id)?.is_some() {
                return Err(StoreError::refused("action_conflict", None));
            }
            if session_ended(tx, &proposal.session_id)? {
                return Err(StoreError::refused("session_ended", None));
            }
            let (state, authorization) = match policy {
                Policy::Confirm => (ActionState::AwaitingConfirmation, None),
                Policy::Permit { policy_version } => (
                    ActionState::Authorized,
                    Some(Authorization::Policy {
                        policy_version: policy_version.clone(),
                    }),
                ),
            };
            let body = serde_json::to_string(proposal)
                .map_err(|e| StoreError::Unavailable(e.to_string()))?;
            let auth = authorization
                .map(|a| serde_json::to_string(&a))
                .transpose()
                .map_err(|e| StoreError::Unavailable(e.to_string()))?;
            tx.execute(
                "INSERT INTO actions (action_id, proposal_id, session_id, tenant, proposal, state,
                   authorization, effect_key, expires_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    proposal.action_id,
                    proposal.proposal_id,
                    proposal.session_id,
                    proposal.scope.tenant,
                    body,
                    state.as_str(),
                    auth,
                    effect_key(proposal),
                    proposal.expires_at_ms,
                    now_ms
                ],
            )?;
            let record = load(tx, "action_id", &proposal.action_id)?.ok_or(StoreError::NotFound)?;
            Ok(Transition {
                record,
                duplicate: false,
            })
        })
    }

    fn decide(&self, decision: &Decision, now_ms: u64) -> Result<Transition, StoreError> {
        let payload =
            serde_json::to_string(decision).map_err(|e| StoreError::Unavailable(e.to_string()))?;
        self.write(|tx| {
            let record = load(tx, "proposal_id", &decision.proposal_id)?.ok_or(StoreError::NotFound)?;
            let seen: Option<String> = tx
                .query_row("SELECT payload FROM decisions WHERE decision_id = ?1", [&decision.decision_id], |r| r.get(0))
                .optional()?;
            if let Some(seen) = seen {
                return if seen == payload {
                    Ok(Transition { record, duplicate: true })
                } else {
                    Err(StoreError::refused("decision_conflict", Some(record)))
                };
            }
            let p = &record.proposal;
            if decision.digest != p.digest {
                return Err(StoreError::refused("digest_mismatch", Some(record)));
            }
            if (decision.tenant.as_str(), decision.app.as_str(), decision.revision.as_str())
                != (p.scope.tenant.as_str(), p.scope.app.as_str(), p.scope.revision.as_str())
            {
                return Err(StoreError::refused("scope_mismatch", Some(record)));
            }
            if record.state != ActionState::AwaitingConfirmation {
                return Err(StoreError::refused("not_awaiting_confirmation", Some(record)));
            }
            if now_ms > p.expires_at_ms {
                let record = set_state(tx, &p.action_id, ActionState::Cancelled, Some("expired"), now_ms)?;
                return Err(StoreError::refused("expired", Some(record)));
            }
            tx.execute(
                "INSERT INTO decisions (decision_id, proposal_id, payload, consumed_at) VALUES (?1, ?2, ?3, ?4)",
                params![decision.decision_id, decision.proposal_id, payload, now_ms],
            )?;
            let record = match decision.verdict {
                Verdict::Reject => set_state(tx, &p.action_id, ActionState::Cancelled, Some("rejected"), now_ms)?,
                Verdict::Approve => {
                    let auth = serde_json::to_string(&Authorization::Decision {
                        decision_id: decision.decision_id.clone(),
                        principal: decision.principal.clone(),
                        policy_version: decision.policy_version.clone(),
                    })
                    .map_err(|e| StoreError::Unavailable(e.to_string()))?;
                    tx.execute(
                        "UPDATE actions SET authorization = ?2 WHERE action_id = ?1",
                        params![p.action_id, auth],
                    )?;
                    set_state(tx, &p.action_id, ActionState::Authorized, None, now_ms)?
                }
            };
            Ok(Transition { record, duplicate: false })
        })
    }

    fn claim(&self, action_id: &str, owner: &str, now_ms: u64) -> Result<Claim, StoreError> {
        self.write(|tx| {
            let record = load(tx, "action_id", action_id)?.ok_or(StoreError::NotFound)?;
            if record.state != ActionState::Authorized {
                let code = match record.state {
                    ActionState::Cancelled => "cancelled",
                    s if s.before_claim() => "not_authorized",
                    _ => "already_claimed",
                };
                return Err(StoreError::refused(code, Some(record)));
            }
            let p = &record.proposal;
            let current_owner: Option<String> = tx
                .query_row(
                    "SELECT owner FROM sessions WHERE session_id = ?1",
                    [&p.session_id],
                    |r| r.get(0),
                )
                .optional()?;
            if current_owner.as_deref() != Some(owner) {
                return Err(StoreError::refused("not_owner", Some(record)));
            }
            // No session-end check is needed here: `end_session` cancels every unclaimed action
            // in the same transaction that ends the session, and refuses new proposals after.
            let fence = if now_ms > p.expires_at_ms {
                Some("expired")
            } else if intent_changed(tx, p)? {
                Some("intent_changed")
            } else {
                None
            };
            if let Some(reason) = fence {
                let record =
                    set_state(tx, action_id, ActionState::Cancelled, Some(reason), now_ms)?;
                return Err(StoreError::refused(reason, Some(record)));
            }
            tx.execute(
                "UPDATE actions SET state = 'executing', attempts = 1, first_attempt_at = ?2,
                   claim_owner = ?3, updated_at = ?2 WHERE action_id = ?1",
                params![action_id, now_ms, owner],
            )?;
            let record = load(tx, "action_id", action_id)?.ok_or(StoreError::NotFound)?;
            Ok(Claim { record })
        })
    }

    fn record_attempt(&self, action_id: &str, now_ms: u64) -> Result<ActionRecord, StoreError> {
        self.write(|tx| {
            let record = load(tx, "action_id", action_id)?.ok_or(StoreError::NotFound)?;
            if !matches!(record.state, ActionState::Executing | ActionState::Unknown) {
                return Err(StoreError::refused("not_executing", Some(record)));
            }
            tx.execute(
                "UPDATE actions SET attempts = attempts + 1, state = 'executing', updated_at = ?2
                 WHERE action_id = ?1",
                params![action_id, now_ms],
            )?;
            load(tx, "action_id", action_id)?.ok_or(StoreError::NotFound)
        })
    }

    fn finish(
        &self,
        action_id: &str,
        outcome: &Outcome,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        self.write(|tx| {
            let record = load(tx, "action_id", action_id)?.ok_or(StoreError::NotFound)?;
            let target = match outcome {
                Outcome::Succeeded { .. } => ActionState::Succeeded,
                Outcome::Failed { .. } => ActionState::Failed,
                Outcome::Unknown { .. } => ActionState::Unknown,
            };
            if record.state.is_final() {
                return if record.state == target {
                    Ok(Transition {
                        record,
                        duplicate: true,
                    })
                } else {
                    Err(StoreError::refused("already_final", Some(record)))
                };
            }
            if !matches!(record.state, ActionState::Executing | ActionState::Unknown) {
                return Err(StoreError::refused("not_executing", Some(record)));
            }
            match outcome {
                Outcome::Succeeded {
                    result,
                    provider_ref,
                } => {
                    tx.execute(
                        "UPDATE actions SET result = ?2, provider_ref = COALESCE(?3, provider_ref),
                           reason = NULL WHERE action_id = ?1",
                        params![action_id, result.to_string(), provider_ref],
                    )?;
                }
                Outcome::Failed { .. } => {}
                Outcome::Unknown {
                    reconciliation_owner,
                    ..
                } => {
                    tx.execute(
                        "UPDATE actions SET reconciliation_owner = ?2 WHERE action_id = ?1",
                        params![action_id, reconciliation_owner],
                    )?;
                }
            }
            let reason = match outcome {
                Outcome::Succeeded { .. } => None,
                Outcome::Failed { reason } | Outcome::Unknown { reason, .. } => {
                    Some(reason.as_str())
                }
            };
            let record = set_state(tx, action_id, target, reason, now_ms)?;
            Ok(Transition {
                record,
                duplicate: false,
            })
        })
    }

    fn cancel(&self, action_id: &str, reason: &str, now_ms: u64) -> Result<Transition, StoreError> {
        self.write(|tx| {
            let record = load(tx, "action_id", action_id)?.ok_or(StoreError::NotFound)?;
            if record.state.before_claim() {
                let record =
                    set_state(tx, action_id, ActionState::Cancelled, Some(reason), now_ms)?;
                return Ok(Transition {
                    record,
                    duplicate: false,
                });
            }
            if record.state == ActionState::Cancelled {
                return Ok(Transition {
                    record,
                    duplicate: true,
                });
            }
            if matches!(record.state, ActionState::Executing | ActionState::Unknown) {
                tx.execute(
                    "UPDATE actions SET revoke_requested = 1, updated_at = ?2 WHERE action_id = ?1",
                    params![action_id, now_ms],
                )?;
            }
            let record = load(tx, "action_id", action_id)?;
            Err(StoreError::refused("already_claimed", record))
        })
    }

    fn end_session(
        &self,
        session_id: &str,
        reason: &str,
        now_ms: u64,
    ) -> Result<Vec<ActionRecord>, StoreError> {
        self.write(|tx| {
            if session_ended(tx, session_id)? {
                return Ok(Vec::new());
            }
            tx.execute(
                "INSERT INTO sessions (session_id, owner, owner_epoch, ended_at, end_reason)
                 VALUES (?1, '', 0, ?2, ?3)
                 ON CONFLICT(session_id) DO UPDATE SET ended_at = ?2, end_reason = ?3",
                params![session_id, now_ms, reason],
            )?;
            let open = load_many(tx, "session_id = ?1", &[&session_id])?;
            cancel_all(tx, open, reason, now_ms)
        })
    }

    fn bump_intent(
        &self,
        session_id: &str,
        key: &str,
        version: u64,
        now_ms: u64,
    ) -> Result<Vec<ActionRecord>, StoreError> {
        self.write(|tx| {
            tx.execute(
                "INSERT INTO intents (session_id, key, version) VALUES (?1, ?2, ?3)
                 ON CONFLICT(session_id, key) DO UPDATE SET version = MAX(version, ?3)",
                params![session_id, key, version],
            )?;
            let open = load_many(tx, "session_id = ?1", &[&session_id])?;
            let stale = open
                .into_iter()
                .filter(|r| {
                    r.proposal
                        .dependency_versions
                        .get(key)
                        .is_some_and(|v| *v < version)
                })
                .collect();
            cancel_all(tx, stale, "intent_changed", now_ms)
        })
    }

    fn expire(&self, now_ms: u64) -> Result<Vec<ActionRecord>, StoreError> {
        self.write(|tx| {
            let due = load_many(
                tx,
                "state IN ('proposed', 'awaiting_confirmation', 'authorized') AND expires_at < ?1",
                &[&now_ms],
            )?;
            cancel_all(tx, due, "expired", now_ms)
        })
    }

    fn get(&self, action_id: &str) -> Result<Option<ActionRecord>, StoreError> {
        self.write(|tx| load(tx, "action_id", action_id))
    }

    fn by_proposal(&self, proposal_id: &str) -> Result<Option<ActionRecord>, StoreError> {
        self.write(|tx| load(tx, "proposal_id", proposal_id))
    }

    fn session_actions(&self, session_id: &str) -> Result<Vec<ActionRecord>, StoreError> {
        self.write(|tx| load_many(tx, "session_id = ?1", &[&session_id]))
    }

    fn unresolved(&self, tenant: &str) -> Result<Vec<ActionRecord>, StoreError> {
        self.write(|tx| {
            load_many(
                tx,
                "tenant = ?1 AND state IN ('executing', 'unknown')",
                &[&tenant],
            )
        })
    }
}
