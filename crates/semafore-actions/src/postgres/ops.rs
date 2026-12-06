//! [`ActionStore`] on PostgreSQL. The rules mirror `store.rs` call for call; the shared D4
//! matrix and property test run against both stores to keep them in step.

use super::{Fail, PostgresStore, unavailable};
use crate::decision::{Decision, Verdict};
use crate::store::{ActionStore, Claim, Outcome, StoreError, Transition};
use crate::{ActionRecord, ActionState, Authorization, Policy, Proposal, effect_key};
use postgres::Transaction;
use postgres::types::ToSql;

type Tx<'a, 'b> = &'a mut Transaction<'b>;

const COLUMNS: &str = "proposal, state, reason, result, authorization_json, effect_key, \
    attempts, first_attempt_at, provider_ref, reconciliation_owner, revoke_requested, updated_at";

/// Milliseconds and versions are `u64` in the API and `BIGINT` in the database.
fn big(v: u64) -> Result<i64, Fail> {
    i64::try_from(v).map_err(|_| Fail::Store(unavailable(format!("{v} does not fit BIGINT"))))
}

fn small(v: i64) -> Result<u64, Fail> {
    u64::try_from(v).map_err(|_| Fail::Store(unavailable(format!("negative stored value {v}"))))
}

fn to_json(v: &impl serde::Serialize) -> Result<String, Fail> {
    serde_json::to_string(v).map_err(|e| Fail::Store(unavailable(e)))
}

fn from_json<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, Fail> {
    serde_json::from_str(text).map_err(|e| Fail::Store(unavailable(e)))
}

/// Namespaces the store's session locks among the database's advisory locks.
const SESSION_LOCK_CLASS: i32 = 0x5efa_0d4a;

/// Serializes this transaction with every other change to `session_id` until it ends.
fn lock_session(tx: Tx, session_id: &str) -> Result<(), Fail> {
    tx.execute(
        "SELECT pg_advisory_xact_lock($1, hashtext($2))",
        &[&SESSION_LOCK_CLASS, &session_id],
    )?;
    Ok(())
}

/// Locks the session of the action whose `column` is `id`. The session of an action never
/// changes, so reading it before the lock is safe; a missing action locks nothing and the
/// caller's own load reports it.
fn lock_action(tx: Tx, column: &str, id: &str) -> Result<(), Fail> {
    let sql = format!("SELECT session_id FROM semafore_actions WHERE {column} = $1");
    if let Some(row) = tx.query_opt(&sql, &[&id])? {
        lock_session(tx, &row.try_get::<_, String>(0)?)?;
    }
    Ok(())
}

fn row_to_record(row: &postgres::Row) -> Result<ActionRecord, Fail> {
    let state: String = row.try_get(1)?;
    let result: Option<String> = row.try_get(3)?;
    let authorization: Option<String> = row.try_get(4)?;
    let attempts: i32 = row.try_get(6)?;
    let first: Option<i64> = row.try_get(7)?;
    Ok(ActionRecord {
        proposal: from_json(&row.try_get::<_, String>(0)?)?,
        state: ActionState::parse(&state)
            .ok_or_else(|| Fail::Store(unavailable(format!("unknown state {state}"))))?,
        reason: row.try_get(2)?,
        result: result.as_deref().map(from_json).transpose()?,
        authorization: authorization.as_deref().map(from_json).transpose()?,
        effect_key: row.try_get(5)?,
        attempts: u32::try_from(attempts)
            .map_err(|_| Fail::Store(unavailable("negative attempts")))?,
        first_attempt_at_ms: first.map(small).transpose()?,
        provider_ref: row.try_get(8)?,
        reconciliation_owner: row.try_get(9)?,
        revoke_requested: row.try_get(10)?,
        updated_at_ms: small(row.try_get(11)?)?,
    })
}

fn load(tx: Tx, column: &str, id: &str) -> Result<Option<ActionRecord>, Fail> {
    let sql = format!("SELECT {COLUMNS} FROM semafore_actions WHERE {column} = $1");
    tx.query_opt(&sql, &[&id])?
        .as_ref()
        .map(row_to_record)
        .transpose()
}

fn must_load(tx: Tx, id: &str) -> Result<ActionRecord, Fail> {
    load(tx, "action_id", id)?.ok_or(Fail::Store(StoreError::NotFound))
}

fn load_many(
    tx: Tx,
    filter: &str,
    args: &[&(dyn ToSql + Sync)],
) -> Result<Vec<ActionRecord>, Fail> {
    let sql = format!("SELECT {COLUMNS} FROM semafore_actions WHERE {filter} ORDER BY seq");
    tx.query(&sql, args)?.iter().map(row_to_record).collect()
}

fn set_state(
    tx: Tx,
    action_id: &str,
    state: ActionState,
    reason: Option<&str>,
    now_ms: u64,
) -> Result<ActionRecord, Fail> {
    tx.execute(
        "UPDATE semafore_actions SET state = $2, reason = $3, updated_at = $4 WHERE action_id = $1",
        &[&action_id, &state.as_str(), &reason, &big(now_ms)?],
    )?;
    must_load(tx, action_id)
}

fn session_ended(tx: Tx, session_id: &str) -> Result<bool, Fail> {
    Ok(tx
        .query_opt(
            "SELECT ended_at IS NOT NULL FROM semafore_action_sessions WHERE session_id = $1",
            &[&session_id],
        )?
        .map(|r| r.try_get::<_, bool>(0))
        .transpose()?
        .unwrap_or(false))
}

fn intent_changed(tx: Tx, proposal: &Proposal) -> Result<bool, Fail> {
    for (key, version) in &proposal.dependency_versions {
        let current: Option<i64> = tx
            .query_opt(
                "SELECT version FROM semafore_action_intents WHERE session_id = $1 AND key = $2",
                &[&proposal.session_id, key],
            )?
            .map(|r| r.try_get(0))
            .transpose()?;
        if current.is_some_and(|c| c > big(*version).unwrap_or(i64::MAX)) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn cancel_all(
    tx: Tx,
    records: Vec<ActionRecord>,
    reason: &str,
    now_ms: u64,
) -> Result<Vec<ActionRecord>, Fail> {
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

fn refused(code: &'static str, record: Option<ActionRecord>) -> Fail {
    Fail::Store(StoreError::Refused {
        code,
        record: record.map(Box::new),
    })
}

fn insert(tx: Tx, proposal: &Proposal, policy: &Policy, now_ms: u64) -> Result<Transition, Fail> {
    lock_session(tx, &proposal.session_id)?;
    if let Some(existing) = load(tx, "proposal_id", &proposal.proposal_id)? {
        return if existing.proposal == *proposal {
            Ok(Transition {
                record: existing,
                duplicate: true,
            })
        } else {
            Err(refused("proposal_conflict", Some(existing)))
        };
    }
    if load(tx, "action_id", &proposal.action_id)?.is_some() {
        return Err(refused("action_conflict", None));
    }
    if session_ended(tx, &proposal.session_id)? {
        return Err(refused("session_ended", None));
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
    let auth = authorization.as_ref().map(to_json).transpose()?;
    tx.execute(
        "INSERT INTO semafore_actions (action_id, proposal_id, session_id, tenant, proposal,
           state, authorization_json, effect_key, expires_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
        &[
            &proposal.action_id,
            &proposal.proposal_id,
            &proposal.session_id,
            &proposal.scope.tenant,
            &to_json(proposal)?,
            &state.as_str(),
            &auth,
            &effect_key(proposal),
            &big(proposal.expires_at_ms)?,
            &big(now_ms)?,
        ],
    )?;
    Ok(Transition {
        record: must_load(tx, &proposal.action_id)?,
        duplicate: false,
    })
}

fn decide(tx: Tx, decision: &Decision, payload: &str, now_ms: u64) -> Result<Transition, Fail> {
    lock_action(tx, "proposal_id", &decision.proposal_id)?;
    let record =
        load(tx, "proposal_id", &decision.proposal_id)?.ok_or(Fail::Store(StoreError::NotFound))?;
    let seen: Option<String> = tx
        .query_opt(
            "SELECT payload FROM semafore_action_decisions WHERE decision_id = $1",
            &[&decision.decision_id],
        )?
        .map(|r| r.try_get(0))
        .transpose()?;
    if let Some(seen) = seen {
        return if seen == payload {
            Ok(Transition {
                record,
                duplicate: true,
            })
        } else {
            Err(refused("decision_conflict", Some(record)))
        };
    }
    let p = record.proposal.clone();
    if decision.digest != p.digest {
        return Err(refused("digest_mismatch", Some(record)));
    }
    if (&decision.tenant, &decision.app, &decision.revision)
        != (&p.scope.tenant, &p.scope.app, &p.scope.revision)
    {
        return Err(refused("scope_mismatch", Some(record)));
    }
    if record.state != ActionState::AwaitingConfirmation {
        return Err(refused("not_awaiting_confirmation", Some(record)));
    }
    if now_ms > p.expires_at_ms {
        let r = set_state(
            tx,
            &p.action_id,
            ActionState::Cancelled,
            Some("expired"),
            now_ms,
        )?;
        return Err(refused("expired", Some(r)));
    }
    tx.execute(
        "INSERT INTO semafore_action_decisions (decision_id, proposal_id, payload, consumed_at)
         VALUES ($1, $2, $3, $4)",
        &[
            &decision.decision_id,
            &decision.proposal_id,
            &payload,
            &big(now_ms)?,
        ],
    )?;
    let record = match decision.verdict {
        Verdict::Reject => set_state(
            tx,
            &p.action_id,
            ActionState::Cancelled,
            Some("rejected"),
            now_ms,
        )?,
        Verdict::Approve => {
            let auth = to_json(&Authorization::Decision {
                decision_id: decision.decision_id.clone(),
                principal: decision.principal.clone(),
                policy_version: decision.policy_version.clone(),
            })?;
            tx.execute(
                "UPDATE semafore_actions SET authorization_json = $2 WHERE action_id = $1",
                &[&p.action_id, &auth],
            )?;
            set_state(tx, &p.action_id, ActionState::Authorized, None, now_ms)?
        }
    };
    Ok(Transition {
        record,
        duplicate: false,
    })
}

fn claim(tx: Tx, action_id: &str, owner: &str, now_ms: u64) -> Result<Claim, Fail> {
    lock_action(tx, "action_id", action_id)?;
    let record = must_load(tx, action_id)?;
    if record.state != ActionState::Authorized {
        let code = match record.state {
            ActionState::Cancelled => "cancelled",
            s if s.before_claim() => "not_authorized",
            _ => "already_claimed",
        };
        return Err(refused(code, Some(record)));
    }
    let p = record.proposal.clone();
    let current_owner: Option<String> = tx
        .query_opt(
            "SELECT owner FROM semafore_action_sessions WHERE session_id = $1",
            &[&p.session_id],
        )?
        .map(|r| r.try_get(0))
        .transpose()?;
    if current_owner.as_deref() != Some(owner) {
        return Err(refused("not_owner", Some(record)));
    }
    // As in SQLite: `end_session` cancels unclaimed actions in the transaction that ends it.
    let fence = if now_ms > p.expires_at_ms {
        Some("expired")
    } else if intent_changed(tx, &p)? {
        Some("intent_changed")
    } else {
        None
    };
    if let Some(reason) = fence {
        let r = set_state(tx, action_id, ActionState::Cancelled, Some(reason), now_ms)?;
        return Err(refused(reason, Some(r)));
    }
    tx.execute(
        "UPDATE semafore_actions SET state = 'executing', attempts = 1, first_attempt_at = $2,
           claim_owner = $3, updated_at = $2 WHERE action_id = $1",
        &[&action_id, &big(now_ms)?, &owner],
    )?;
    Ok(Claim {
        record: must_load(tx, action_id)?,
    })
}

fn finish(tx: Tx, action_id: &str, outcome: &Outcome, now_ms: u64) -> Result<Transition, Fail> {
    lock_action(tx, "action_id", action_id)?;
    let record = must_load(tx, action_id)?;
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
            Err(refused("already_final", Some(record)))
        };
    }
    if !matches!(record.state, ActionState::Executing | ActionState::Unknown) {
        return Err(refused("not_executing", Some(record)));
    }
    let reason = match outcome {
        Outcome::Succeeded {
            result,
            provider_ref,
        } => {
            tx.execute(
                "UPDATE semafore_actions SET result = $2,
                   provider_ref = COALESCE($3, provider_ref), reason = NULL WHERE action_id = $1",
                &[&action_id, &result.to_string(), provider_ref],
            )?;
            None
        }
        Outcome::Failed { reason } => Some(reason.as_str()),
        Outcome::Unknown {
            reason,
            reconciliation_owner,
        } => {
            tx.execute(
                "UPDATE semafore_actions SET reconciliation_owner = $2 WHERE action_id = $1",
                &[&action_id, reconciliation_owner],
            )?;
            Some(reason.as_str())
        }
    };
    Ok(Transition {
        record: set_state(tx, action_id, target, reason, now_ms)?,
        duplicate: false,
    })
}

fn cancel(tx: Tx, action_id: &str, reason: &str, now_ms: u64) -> Result<Transition, Fail> {
    lock_action(tx, "action_id", action_id)?;
    let record = must_load(tx, action_id)?;
    if record.state.before_claim() {
        return Ok(Transition {
            record: set_state(tx, action_id, ActionState::Cancelled, Some(reason), now_ms)?,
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
            "UPDATE semafore_actions SET revoke_requested = TRUE, updated_at = $2
             WHERE action_id = $1",
            &[&action_id, &big(now_ms)?],
        )?;
    }
    let record = load(tx, "action_id", action_id)?;
    Err(refused("already_claimed", record))
}

fn take_ownership(tx: Tx, session_id: &str, owner: &str) -> Result<u64, Fail> {
    lock_session(tx, session_id)?;
    if session_ended(tx, session_id)? {
        return Err(refused("session_ended", None));
    }
    let row = tx.query_one(
        "INSERT INTO semafore_action_sessions AS s (session_id, owner, owner_epoch)
         VALUES ($1, $2, 1)
         ON CONFLICT (session_id) DO UPDATE SET owner = $2,
           owner_epoch = s.owner_epoch + CASE WHEN s.owner <> $2 THEN 1 ELSE 0 END
         RETURNING owner_epoch",
        &[&session_id, &owner],
    )?;
    small(row.try_get(0)?)
}

fn end_session(
    tx: Tx,
    session_id: &str,
    reason: &str,
    now_ms: u64,
) -> Result<Vec<ActionRecord>, Fail> {
    lock_session(tx, session_id)?;
    if session_ended(tx, session_id)? {
        return Ok(Vec::new());
    }
    tx.execute(
        "INSERT INTO semafore_action_sessions (session_id, owner, owner_epoch, ended_at, end_reason)
         VALUES ($1, '', 0, $2, $3)
         ON CONFLICT (session_id) DO UPDATE SET ended_at = $2, end_reason = $3",
        &[&session_id, &big(now_ms)?, &reason],
    )?;
    let open = load_many(tx, "session_id = $1", &[&session_id])?;
    cancel_all(tx, open, reason, now_ms)
}

fn bump_intent(
    tx: Tx,
    session_id: &str,
    key: &str,
    version: u64,
    now_ms: u64,
) -> Result<Vec<ActionRecord>, Fail> {
    lock_session(tx, session_id)?;
    tx.execute(
        "INSERT INTO semafore_action_intents AS i (session_id, key, version) VALUES ($1, $2, $3)
         ON CONFLICT (session_id, key) DO UPDATE SET version = GREATEST(i.version, $3)",
        &[&session_id, &key, &big(version)?],
    )?;
    let open = load_many(tx, "session_id = $1", &[&session_id])?;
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
}

/// Cancels unclaimed actions past their expiry, across sessions: finds them, locks their
/// sessions in sorted order (so two callers cannot deadlock), then reloads them under the
/// locks, since a claim may have taken one meanwhile.
fn expire(tx: Tx, now_ms: u64) -> Result<Vec<ActionRecord>, Fail> {
    const DUE: &str =
        "state IN ('proposed', 'awaiting_confirmation', 'authorized') AND expires_at < $1";
    let now = big(now_ms)?;
    let candidates = load_many(tx, DUE, &[&now])?;
    let sessions: std::collections::BTreeSet<String> = candidates
        .into_iter()
        .map(|r| r.proposal.session_id)
        .collect();
    for session in &sessions {
        lock_session(tx, session)?;
    }
    let due = load_many(tx, DUE, &[&now])?
        .into_iter()
        .filter(|r| sessions.contains(&r.proposal.session_id))
        .collect();
    cancel_all(tx, due, "expired", now_ms)
}

impl ActionStore for PostgresStore {
    fn take_ownership(
        &self,
        session_id: &str,
        owner: &str,
        _now_ms: u64,
    ) -> Result<u64, StoreError> {
        let (s, o) = (session_id.to_owned(), owner.to_owned());
        self.write(move |tx| take_ownership(tx, &s, &o))
    }

    fn insert(
        &self,
        proposal: &Proposal,
        policy: &Policy,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        let (p, pol) = (proposal.clone(), policy.clone());
        self.write(move |tx| insert(tx, &p, &pol, now_ms))
    }

    fn decide(&self, decision: &Decision, now_ms: u64) -> Result<Transition, StoreError> {
        let payload = serde_json::to_string(decision).map_err(unavailable)?;
        let d = decision.clone();
        self.write(move |tx| decide(tx, &d, &payload, now_ms))
    }

    fn claim(&self, action_id: &str, owner: &str, now_ms: u64) -> Result<Claim, StoreError> {
        let (a, o) = (action_id.to_owned(), owner.to_owned());
        self.write(move |tx| claim(tx, &a, &o, now_ms))
    }

    fn record_attempt(&self, action_id: &str, now_ms: u64) -> Result<ActionRecord, StoreError> {
        let a = action_id.to_owned();
        self.write(move |tx| {
            lock_action(tx, "action_id", &a)?;
            let record = must_load(tx, &a)?;
            if !matches!(record.state, ActionState::Executing | ActionState::Unknown) {
                return Err(refused("not_executing", Some(record)));
            }
            tx.execute(
                "UPDATE semafore_actions SET attempts = attempts + 1, state = 'executing',
                   updated_at = $2 WHERE action_id = $1",
                &[&a, &big(now_ms)?],
            )?;
            must_load(tx, &a)
        })
    }

    fn finish(
        &self,
        action_id: &str,
        outcome: &Outcome,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        let (a, o) = (action_id.to_owned(), outcome.clone());
        self.write(move |tx| finish(tx, &a, &o, now_ms))
    }

    fn cancel(&self, action_id: &str, reason: &str, now_ms: u64) -> Result<Transition, StoreError> {
        let (a, r) = (action_id.to_owned(), reason.to_owned());
        self.write(move |tx| cancel(tx, &a, &r, now_ms))
    }

    fn end_session(
        &self,
        session_id: &str,
        reason: &str,
        now_ms: u64,
    ) -> Result<Vec<ActionRecord>, StoreError> {
        let (s, r) = (session_id.to_owned(), reason.to_owned());
        self.write(move |tx| end_session(tx, &s, &r, now_ms))
    }

    fn bump_intent(
        &self,
        session_id: &str,
        key: &str,
        version: u64,
        now_ms: u64,
    ) -> Result<Vec<ActionRecord>, StoreError> {
        let (s, k) = (session_id.to_owned(), key.to_owned());
        self.write(move |tx| bump_intent(tx, &s, &k, version, now_ms))
    }

    fn expire(&self, now_ms: u64) -> Result<Vec<ActionRecord>, StoreError> {
        self.write(move |tx| expire(tx, now_ms))
    }

    fn get(&self, action_id: &str) -> Result<Option<ActionRecord>, StoreError> {
        let a = action_id.to_owned();
        self.write(move |tx| load(tx, "action_id", &a))
    }

    fn by_proposal(&self, proposal_id: &str) -> Result<Option<ActionRecord>, StoreError> {
        let p = proposal_id.to_owned();
        self.write(move |tx| load(tx, "proposal_id", &p))
    }

    fn session_actions(&self, session_id: &str) -> Result<Vec<ActionRecord>, StoreError> {
        let s = session_id.to_owned();
        self.write(move |tx| load_many(tx, "session_id = $1", &[&s]))
    }

    fn unresolved(&self, tenant: &str) -> Result<Vec<ActionRecord>, StoreError> {
        let t = tenant.to_owned();
        self.write(move |tx| {
            load_many(
                tx,
                "tenant = $1 AND state IN ('executing', 'unknown')",
                &[&t],
            )
        })
    }
}
