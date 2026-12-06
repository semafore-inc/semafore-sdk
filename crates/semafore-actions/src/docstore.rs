//! [`ActionStore`] over any [`StoreBackend`]: the D4 rules of [`crate::doc`] applied to one
//! session document at a time with an optimistic compare-and-set.
//!
//! Each change loads its session's document, applies one rule to a copy and saves it only
//! if the stored version has not moved; otherwise it reloads and applies the rule again. So
//! every change to a session sees all earlier ones, and two runtimes can never both claim an
//! action or both consume a decision. Refusals that changed the document (an expired claim
//! cancels the action) are saved too, as the SQL stores always did.
//!
//! IDs are unique across sessions through the backend's names: `proposal:<id>`,
//! `action:<id>` and `decision:<id>` are bound to a session before its document records
//! them. A name bound by an insert that was then refused stays bound to that session; IDs are
//! random, so another session never needs it.

use crate::backend::{Saved, StoreBackend};
use crate::decision::Decision;
use crate::doc::SessionDoc;
use crate::store::{ActionStore, Claim, Outcome, StoreError, Transition};
use crate::{ActionRecord, Policy, Proposal};
use std::time::Duration;

/// Attempts before a change gives up under contention and fails closed.
const MAX_ATTEMPTS: u32 = 64;

/// Durable actions in any document backend.
pub struct DocStore<B> {
    backend: B,
}

fn unavailable(e: impl std::fmt::Display) -> StoreError {
    StoreError::Unavailable(e.to_string())
}

fn refused(code: &'static str, record: Option<ActionRecord>) -> StoreError {
    StoreError::Refused {
        code,
        record: record.map(Box::new),
    }
}

/// Short, growing, slightly spread pauses so conflicting runtimes stop colliding.
fn backoff(attempt: u32) {
    if attempt < 2 {
        return;
    }
    let spread = u64::from(std::process::id() ^ attempt.wrapping_mul(2_654_435_761)) % 200;
    let micros = (50u64 << attempt.min(10)).min(20_000) + spread;
    std::thread::sleep(Duration::from_micros(micros));
}

impl<B: StoreBackend> DocStore<B> {
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    fn load(&self, session_id: &str) -> Result<Option<(u64, SessionDoc)>, StoreError> {
        self.backend
            .load(session_id)?
            .map(|s| {
                let doc: SessionDoc = serde_json::from_slice(&s.doc).map_err(unavailable)?;
                if doc.session_id != session_id {
                    return Err(unavailable(format!(
                        "document for {session_id} holds session {}",
                        doc.session_id
                    )));
                }
                Ok((s.version, doc))
            })
            .transpose()
    }

    /// Applies `rule` to the session's latest document and saves the result atomically.
    fn update<T>(
        &self,
        session_id: &str,
        mut rule: impl FnMut(&mut SessionDoc) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        for attempt in 0..MAX_ATTEMPTS {
            backoff(attempt);
            let (version, before) = match self.load(session_id)? {
                Some((v, doc)) => (Some(v), doc),
                None => (None, SessionDoc::new(session_id)),
            };
            let mut doc = before.clone();
            let out = rule(&mut doc);
            if matches!(out, Err(StoreError::Unavailable(_))) || doc == before {
                return out;
            }
            let bytes = serde_json::to_vec(&doc).map_err(unavailable)?;
            match self
                .backend
                .save(session_id, version, &bytes, &doc.summary())?
            {
                Saved::Ok => return out,
                Saved::Conflict => continue,
            }
        }
        Err(unavailable(format!(
            "session {session_id} changed concurrently {MAX_ATTEMPTS} times in a row"
        )))
    }

    /// The document of the session `name` is bound to, if both exist.
    fn find(&self, name: &str) -> Result<Option<SessionDoc>, StoreError> {
        let Some(session) = self.backend.lookup(name)? else {
            return Ok(None);
        };
        Ok(self.load(&session)?.map(|(_, d)| d))
    }

    fn session_of(&self, name: &str) -> Result<String, StoreError> {
        self.backend.lookup(name)?.ok_or(StoreError::NotFound)
    }
}

impl<B: StoreBackend> ActionStore for DocStore<B> {
    fn take_ownership(
        &self,
        session_id: &str,
        owner: &str,
        _now_ms: u64,
    ) -> Result<u64, StoreError> {
        self.update(session_id, |d| d.take_ownership(owner))
    }

    fn insert(
        &self,
        proposal: &Proposal,
        policy: &Policy,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        let session = &proposal.session_id;
        let names = [
            format!("proposal:{}", proposal.proposal_id),
            format!("action:{}", proposal.action_id),
        ];
        // The same proposal or action ID in another session.
        if let Some(doc) = self.find(&names[0])?
            && doc.session_id != *session
            && let Some(existing) = doc.by_proposal(&proposal.proposal_id)
        {
            return Err(refused("proposal_conflict", Some(existing.clone())));
        }
        if let Some(doc) = self.find(&names[1])?
            && doc.session_id != *session
            && doc.by_action(&proposal.action_id).is_some()
        {
            return Err(refused("action_conflict", None));
        }
        self.update(session, |d| {
            // Within the session the rule itself finds duplicates and conflicts; bind the
            // IDs only for a proposal it is about to record.
            if d.ended.is_none() && d.by_proposal(&proposal.proposal_id).is_none() {
                if self.backend.reserve(&names[0], session)? != *session {
                    return Err(refused("proposal_conflict", None));
                }
                if self.backend.reserve(&names[1], session)? != *session {
                    return Err(refused("action_conflict", None));
                }
            }
            d.insert(proposal, policy, now_ms)
        })
    }

    fn decide(&self, decision: &Decision, now_ms: u64) -> Result<Transition, StoreError> {
        let payload = serde_json::to_string(decision).map_err(unavailable)?;
        let session = self.session_of(&format!("proposal:{}", decision.proposal_id))?;
        let name = format!("decision:{}", decision.decision_id);
        self.update(&session, |d| {
            let fresh = !d.decisions.contains_key(&decision.decision_id);
            if fresh && d.by_proposal(&decision.proposal_id).is_some() {
                // A decision ID already consumed by another session's proposal.
                if self.backend.reserve(&name, &session)? != session {
                    let record = d.by_proposal(&decision.proposal_id).cloned();
                    return Err(refused("decision_conflict", record));
                }
            }
            d.decide(decision, &payload, now_ms)
        })
    }

    fn claim(&self, action_id: &str, owner: &str, now_ms: u64) -> Result<Claim, StoreError> {
        let session = self.session_of(&format!("action:{action_id}"))?;
        self.update(&session, |d| d.claim(action_id, owner, now_ms))
    }

    fn record_attempt(&self, action_id: &str, now_ms: u64) -> Result<ActionRecord, StoreError> {
        let session = self.session_of(&format!("action:{action_id}"))?;
        self.update(&session, |d| d.record_attempt(action_id, now_ms))
    }

    fn finish(
        &self,
        action_id: &str,
        outcome: &Outcome,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        let session = self.session_of(&format!("action:{action_id}"))?;
        self.update(&session, |d| d.finish(action_id, outcome, now_ms))
    }

    fn cancel(&self, action_id: &str, reason: &str, now_ms: u64) -> Result<Transition, StoreError> {
        let session = self.session_of(&format!("action:{action_id}"))?;
        self.update(&session, |d| d.cancel(action_id, reason, now_ms))
    }

    fn end_session(
        &self,
        session_id: &str,
        reason: &str,
        now_ms: u64,
    ) -> Result<Vec<ActionRecord>, StoreError> {
        self.update(session_id, |d| Ok(d.end_session(reason, now_ms)))
    }

    fn bump_intent(
        &self,
        session_id: &str,
        key: &str,
        version: u64,
        now_ms: u64,
    ) -> Result<Vec<ActionRecord>, StoreError> {
        self.update(session_id, |d| Ok(d.bump_intent(key, version, now_ms)))
    }

    fn expire(&self, now_ms: u64) -> Result<Vec<ActionRecord>, StoreError> {
        let mut out = Vec::new();
        for session in self.backend.expiring(now_ms)? {
            out.extend(self.update(&session, |d| Ok(d.expire(now_ms)))?);
        }
        Ok(out)
    }

    fn get(&self, action_id: &str) -> Result<Option<ActionRecord>, StoreError> {
        Ok(self
            .find(&format!("action:{action_id}"))?
            .and_then(|d| d.by_action(action_id).cloned()))
    }

    fn by_proposal(&self, proposal_id: &str) -> Result<Option<ActionRecord>, StoreError> {
        Ok(self
            .find(&format!("proposal:{proposal_id}"))?
            .and_then(|d| d.by_proposal(proposal_id).cloned()))
    }

    fn session_actions(&self, session_id: &str) -> Result<Vec<ActionRecord>, StoreError> {
        Ok(self
            .load(session_id)?
            .map(|(_, d)| d.actions.into_iter().map(|e| e.record).collect())
            .unwrap_or_default())
    }

    fn unresolved(&self, tenant: &str) -> Result<Vec<ActionRecord>, StoreError> {
        let mut out = Vec::new();
        for session in self.backend.unresolved(tenant)? {
            if let Some((_, d)) = self.load(&session)? {
                out.extend(d.actions.into_iter().map(|e| e.record).filter(|r| {
                    r.proposal.scope.tenant == tenant
                        && matches!(
                            r.state,
                            crate::ActionState::Executing | crate::ActionState::Unknown
                        )
                }));
            }
        }
        // Oldest first, as before: by proposal time, then ID for a stable order.
        out.sort_by(|a, b| {
            (a.proposal.created_at_ms, &a.proposal.action_id)
                .cmp(&(b.proposal.created_at_ms, &b.proposal.action_id))
        });
        Ok(out)
    }
}
