//! The D4 rules as pure changes to one session's document.
//!
//! Every rule reads and changes a single [`SessionDoc`]; [`DocStore`](crate::DocStore)
//! loads the document, applies a rule and saves it with a compare-and-set, so a rule always
//! sees the latest committed state of its session. Nothing here does I/O.

use crate::decision::{Decision, Verdict};
use crate::store::{Claim, Outcome, StoreError, Transition};
use crate::{ActionRecord, ActionState, Authorization, Policy, Proposal, effect_key};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Everything durable about one session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionDoc {
    pub session_id: String,
    /// The tenant of its actions, once it has one.
    pub tenant: Option<String>,
    /// The runtime that owns the session, and how many owners it has had.
    pub owner: Option<String>,
    pub owner_epoch: u64,
    pub ended: Option<Ended>,
    /// Latest version of each context key the session's proposals may depend on.
    pub intents: BTreeMap<String, u64>,
    /// Actions in the order they were proposed.
    pub actions: Vec<Entry>,
    /// Consumed decisions by ID, as their canonical JSON.
    pub decisions: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ended {
    pub at_ms: u64,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub record: ActionRecord,
    pub claim_owner: Option<String>,
}

fn refused(code: &'static str, record: Option<ActionRecord>) -> StoreError {
    StoreError::Refused {
        code,
        record: record.map(Box::new),
    }
}

impl SessionDoc {
    pub fn new(session_id: &str) -> Self {
        Self {
            session_id: session_id.to_owned(),
            tenant: None,
            owner: None,
            owner_epoch: 0,
            ended: None,
            intents: BTreeMap::new(),
            actions: Vec::new(),
            decisions: BTreeMap::new(),
        }
    }

    /// What the backend indexes, derived from the document.
    pub fn summary(&self) -> crate::backend::Summary {
        crate::backend::Summary {
            tenant: self.tenant.clone(),
            next_expiry_ms: self
                .actions
                .iter()
                .filter(|e| e.record.state.before_claim())
                .map(|e| e.record.proposal.expires_at_ms)
                .min(),
            unresolved: self.actions.iter().any(|e| {
                matches!(
                    e.record.state,
                    ActionState::Executing | ActionState::Unknown
                )
            }),
        }
    }

    pub fn by_action(&self, action_id: &str) -> Option<&ActionRecord> {
        self.actions
            .iter()
            .map(|e| &e.record)
            .find(|r| r.proposal.action_id == action_id)
    }

    pub fn by_proposal(&self, proposal_id: &str) -> Option<&ActionRecord> {
        self.actions
            .iter()
            .map(|e| &e.record)
            .find(|r| r.proposal.proposal_id == proposal_id)
    }

    fn entry(&mut self, action_id: &str) -> Result<&mut Entry, StoreError> {
        self.actions
            .iter_mut()
            .find(|e| e.record.proposal.action_id == action_id)
            .ok_or(StoreError::NotFound)
    }

    fn set_state(
        &mut self,
        action_id: &str,
        state: ActionState,
        reason: Option<&str>,
        now_ms: u64,
    ) -> Result<ActionRecord, StoreError> {
        let e = self.entry(action_id)?;
        e.record.state = state;
        e.record.reason = reason.map(str::to_owned);
        e.record.updated_at_ms = now_ms;
        Ok(e.record.clone())
    }

    fn cancel_where(
        &mut self,
        keep: impl Fn(&ActionRecord) -> bool,
        reason: &str,
        now_ms: u64,
    ) -> Vec<ActionRecord> {
        self.actions
            .iter_mut()
            .filter(|e| e.record.state.before_claim() && keep(&e.record))
            .map(|e| {
                e.record.state = ActionState::Cancelled;
                e.record.reason = Some(reason.to_owned());
                e.record.updated_at_ms = now_ms;
                e.record.clone()
            })
            .collect()
    }

    fn intent_changed(&self, proposal: &Proposal) -> bool {
        proposal
            .dependency_versions
            .iter()
            .any(|(key, version)| self.intents.get(key).is_some_and(|c| c > version))
    }

    /// Records `owner` and returns its epoch; a different owner bumps the epoch.
    pub fn take_ownership(&mut self, owner: &str) -> Result<u64, StoreError> {
        if self.ended.is_some() {
            return Err(refused("session_ended", None));
        }
        match self.owner.as_deref() {
            None => self.owner_epoch = 1,
            Some(o) if o != owner => self.owner_epoch += 1,
            Some(_) => {}
        }
        self.owner = Some(owner.to_owned());
        Ok(self.owner_epoch)
    }

    /// Writes a proposal. The caller has checked that its IDs are not used by another
    /// session; a repeat of the same proposal here is a duplicate.
    pub fn insert(
        &mut self,
        proposal: &Proposal,
        policy: &Policy,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        if let Some(existing) = self.by_proposal(&proposal.proposal_id) {
            return if existing.proposal == *proposal {
                Ok(Transition {
                    record: existing.clone(),
                    duplicate: true,
                })
            } else {
                Err(refused("proposal_conflict", Some(existing.clone())))
            };
        }
        if self.by_action(&proposal.action_id).is_some() {
            return Err(refused("action_conflict", None));
        }
        if self.ended.is_some() {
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
        let record = ActionRecord {
            proposal: proposal.clone(),
            state,
            reason: None,
            result: None,
            authorization,
            effect_key: effect_key(proposal),
            attempts: 0,
            first_attempt_at_ms: None,
            provider_ref: None,
            reconciliation_owner: None,
            revoke_requested: false,
            updated_at_ms: now_ms,
        };
        self.tenant
            .get_or_insert_with(|| proposal.scope.tenant.clone());
        self.actions.push(Entry {
            record: record.clone(),
            claim_owner: None,
        });
        Ok(Transition {
            record,
            duplicate: false,
        })
    }

    /// Applies a verified decision once. `payload` is its canonical JSON.
    pub fn decide(
        &mut self,
        decision: &Decision,
        payload: &str,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        let record = self
            .by_proposal(&decision.proposal_id)
            .cloned()
            .ok_or(StoreError::NotFound)?;
        if let Some(seen) = self.decisions.get(&decision.decision_id) {
            return if seen == payload {
                Ok(Transition {
                    record,
                    duplicate: true,
                })
            } else {
                Err(refused("decision_conflict", Some(record)))
            };
        }
        let p = &record.proposal;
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
        let action_id = p.action_id.clone();
        if now_ms > p.expires_at_ms {
            let r = self.set_state(&action_id, ActionState::Cancelled, Some("expired"), now_ms)?;
            return Err(refused("expired", Some(r)));
        }
        self.decisions
            .insert(decision.decision_id.clone(), payload.to_owned());
        let record = match decision.verdict {
            Verdict::Reject => {
                self.set_state(&action_id, ActionState::Cancelled, Some("rejected"), now_ms)?
            }
            Verdict::Approve => {
                self.entry(&action_id)?.record.authorization = Some(Authorization::Decision {
                    decision_id: decision.decision_id.clone(),
                    principal: decision.principal.clone(),
                    policy_version: decision.policy_version.clone(),
                });
                self.set_state(&action_id, ActionState::Authorized, None, now_ms)?
            }
        };
        Ok(Transition {
            record,
            duplicate: false,
        })
    }

    /// Checks intent, owner, expiry and authorization, then marks the action `executing`.
    pub fn claim(
        &mut self,
        action_id: &str,
        owner: &str,
        now_ms: u64,
    ) -> Result<Claim, StoreError> {
        let record = self
            .by_action(action_id)
            .cloned()
            .ok_or(StoreError::NotFound)?;
        if record.state != ActionState::Authorized {
            let code = match record.state {
                ActionState::Cancelled => "cancelled",
                s if s.before_claim() => "not_authorized",
                _ => "already_claimed",
            };
            return Err(refused(code, Some(record)));
        }
        if self.owner.as_deref() != Some(owner) {
            return Err(refused("not_owner", Some(record)));
        }
        // `end_session` cancels every unclaimed action when it ends the session.
        let fence = if now_ms > record.proposal.expires_at_ms {
            Some("expired")
        } else if self.intent_changed(&record.proposal) {
            Some("intent_changed")
        } else {
            None
        };
        if let Some(reason) = fence {
            let r = self.set_state(action_id, ActionState::Cancelled, Some(reason), now_ms)?;
            return Err(refused(reason, Some(r)));
        }
        let e = self.entry(action_id)?;
        e.record.state = ActionState::Executing;
        e.record.attempts = 1;
        e.record.first_attempt_at_ms = Some(now_ms);
        e.record.updated_at_ms = now_ms;
        e.claim_owner = Some(owner.to_owned());
        Ok(Claim {
            record: e.record.clone(),
        })
    }

    pub fn record_attempt(
        &mut self,
        action_id: &str,
        now_ms: u64,
    ) -> Result<ActionRecord, StoreError> {
        let e = self.entry(action_id)?;
        if !matches!(
            e.record.state,
            ActionState::Executing | ActionState::Unknown
        ) {
            return Err(refused("not_executing", Some(e.record.clone())));
        }
        e.record.attempts += 1;
        e.record.state = ActionState::Executing;
        e.record.updated_at_ms = now_ms;
        Ok(e.record.clone())
    }

    pub fn finish(
        &mut self,
        action_id: &str,
        outcome: &Outcome,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        let e = self.entry(action_id)?;
        let target = match outcome {
            Outcome::Succeeded { .. } => ActionState::Succeeded,
            Outcome::Failed { .. } => ActionState::Failed,
            Outcome::Unknown { .. } => ActionState::Unknown,
        };
        if e.record.state.is_final() {
            return if e.record.state == target {
                Ok(Transition {
                    record: e.record.clone(),
                    duplicate: true,
                })
            } else {
                Err(refused("already_final", Some(e.record.clone())))
            };
        }
        if !matches!(
            e.record.state,
            ActionState::Executing | ActionState::Unknown
        ) {
            return Err(refused("not_executing", Some(e.record.clone())));
        }
        let r = &mut e.record;
        r.reason = match outcome {
            Outcome::Succeeded {
                result,
                provider_ref,
            } => {
                r.result = Some(result.clone());
                if provider_ref.is_some() {
                    r.provider_ref.clone_from(provider_ref);
                }
                None
            }
            Outcome::Failed { reason } => Some(reason.clone()),
            Outcome::Unknown {
                reason,
                reconciliation_owner,
            } => {
                r.reconciliation_owner = Some(reconciliation_owner.clone());
                Some(reason.clone())
            }
        };
        r.state = target;
        r.updated_at_ms = now_ms;
        Ok(Transition {
            record: r.clone(),
            duplicate: false,
        })
    }

    pub fn cancel(
        &mut self,
        action_id: &str,
        reason: &str,
        now_ms: u64,
    ) -> Result<Transition, StoreError> {
        let e = self.entry(action_id)?;
        if e.record.state.before_claim() {
            let record = self.set_state(action_id, ActionState::Cancelled, Some(reason), now_ms)?;
            return Ok(Transition {
                record,
                duplicate: false,
            });
        }
        if e.record.state == ActionState::Cancelled {
            return Ok(Transition {
                record: e.record.clone(),
                duplicate: true,
            });
        }
        if matches!(
            e.record.state,
            ActionState::Executing | ActionState::Unknown
        ) {
            e.record.revoke_requested = true;
            e.record.updated_at_ms = now_ms;
        }
        Err(refused("already_claimed", Some(e.record.clone())))
    }

    /// Ends the session once: cancels unclaimed actions and fences future claims.
    pub fn end_session(&mut self, reason: &str, now_ms: u64) -> Vec<ActionRecord> {
        if self.ended.is_some() {
            return Vec::new();
        }
        self.ended = Some(Ended {
            at_ms: now_ms,
            reason: reason.to_owned(),
        });
        self.cancel_where(|_| true, reason, now_ms)
    }

    pub fn bump_intent(&mut self, key: &str, version: u64, now_ms: u64) -> Vec<ActionRecord> {
        let current = self.intents.entry(key.to_owned()).or_insert(version);
        *current = (*current).max(version);
        self.cancel_where(
            |r| {
                r.proposal
                    .dependency_versions
                    .get(key)
                    .is_some_and(|v| *v < version)
            },
            "intent_changed",
            now_ms,
        )
    }

    pub fn expire(&mut self, now_ms: u64) -> Vec<ActionRecord> {
        self.cancel_where(|r| r.proposal.expires_at_ms < now_ms, "expired", now_ms)
    }
}
