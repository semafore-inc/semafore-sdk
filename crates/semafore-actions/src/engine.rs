//! Dispatch and reconciliation: claim, call the provider, record what is known.
//!
//! The engine never calls a provider without a committed claim, never invents a new effect
//! key for an ambiguous effect, and records `failed` only when the provider rejected the
//! request or an authoritative readback says the effect is absent. A lost reply is resolved
//! by readback, by a retry with the same key inside the provider's demonstrated idempotency
//! window, or else left `unknown` with a named reconciliation owner.

use crate::ActionRecord;
use crate::store::{ActionStore, Outcome, StoreError};
use serde_json::Value;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// The immutable, validated request a provider receives.
#[derive(Clone, Debug, PartialEq)]
pub struct EffectRequest {
    pub action_id: String,
    pub tenant: String,
    pub name: String,
    pub schema_version: u32,
    pub arguments: Value,
    /// The same on every attempt; providers that support it deduplicate on this key.
    pub effect_key: String,
    pub attempt: u32,
}

/// A definite answer from the provider.
#[derive(Clone, Debug, PartialEq)]
pub enum EffectOutcome {
    Succeeded {
        result: Value,
        provider_ref: Option<String>,
    },
    /// The provider refused the request: the effect did not happen.
    Rejected { reason: String },
}

/// No definite answer: the reply was lost, timed out, or the connection broke. The effect may
/// or may not have happened.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("effect outcome unknown: {reason}")]
pub struct EffectError {
    pub reason: String,
}

/// An authoritative read of the provider's own record for an effect key.
#[derive(Clone, Debug, PartialEq)]
pub enum Readback {
    Found(EffectOutcome),
    /// The provider has no such effect, authoritatively.
    Absent,
    /// The provider cannot say (no readback, or it failed).
    Unavailable,
}

/// What the provider has shown about repeating a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Idempotency {
    /// Repeating may repeat the effect: never retried.
    None,
    /// A repeat with the same key within `window_ms` of the first attempt has no second effect.
    SameKey { window_ms: u64 },
}

/// The customer's executor for one action type.
pub trait Executor: Send + Sync {
    fn execute(&self, request: EffectRequest) -> BoxFuture<'_, Result<EffectOutcome, EffectError>>;

    fn readback(&self, _effect_key: &str) -> BoxFuture<'_, Readback> {
        Box::pin(async { Readback::Unavailable })
    }

    fn idempotency(&self) -> Idempotency {
        Idempotency::None
    }
}

/// The result of a dispatch: the action as stored afterwards.
pub type Dispatch = Result<ActionRecord, StoreError>;

/// Drives claims and outcomes against a store for one runtime owner.
#[derive(Clone)]
pub struct Engine {
    store: Arc<dyn ActionStore>,
    owner: String,
    reconciliation_owner: String,
    max_attempts: u32,
    clock: Arc<dyn Fn() -> u64 + Send + Sync>,
}

impl Engine {
    /// `owner` is this runtime instance (it must hold the session's ownership in the store);
    /// `reconciliation_owner` is who settles `unknown` outcomes (for example the customer's
    /// operations queue).
    pub fn new(
        store: Arc<dyn ActionStore>,
        owner: impl Into<String>,
        reconciliation_owner: impl Into<String>,
    ) -> Self {
        Self {
            store,
            owner: owner.into(),
            reconciliation_owner: reconciliation_owner.into(),
            max_attempts: 3,
            clock: Arc::new(system_ms),
        }
    }

    /// Uses `clock` (milliseconds since the Unix epoch) instead of the system clock.
    pub fn with_clock(mut self, clock: Arc<dyn Fn() -> u64 + Send + Sync>) -> Self {
        self.clock = clock;
        self
    }

    /// At most this many attempts with one key (default 3).
    pub fn with_max_attempts(mut self, attempts: u32) -> Self {
        self.max_attempts = attempts.max(1);
        self
    }

    pub fn store(&self) -> &Arc<dyn ActionStore> {
        &self.store
    }

    pub fn now(&self) -> u64 {
        (self.clock)()
    }

    /// Claims an authorized action and runs it. Refusals (fenced, expired, not owner,
    /// store unavailable) return the store's error and call nothing.
    pub async fn dispatch(&self, action_id: &str, executor: &dyn Executor) -> Dispatch {
        let (store, id, owner, now) = (
            self.store.clone(),
            action_id.to_owned(),
            self.owner.clone(),
            self.now(),
        );
        let claim = blocking(move || store.claim(&id, &owner, now)).await?;
        self.run(claim.record, executor).await
    }

    /// Settles an action left `executing` by a crashed runtime, or `unknown`: reads back
    /// first, retries with the same key only inside the idempotency window. Call it only for
    /// claims no live runtime still holds.
    pub async fn reconcile(&self, action_id: &str, executor: &dyn Executor) -> Dispatch {
        let (store, id) = (self.store.clone(), action_id.to_owned());
        let record = blocking(move || store.get(&id))
            .await?
            .ok_or(StoreError::NotFound)?;
        if !matches!(
            record.state,
            crate::ActionState::Executing | crate::ActionState::Unknown
        ) {
            return Ok(record);
        }
        let reason = record
            .reason
            .clone()
            .unwrap_or_else(|| "runtime stopped during the call".into());
        self.resolve(record, executor, reason).await
    }

    async fn run(&self, mut record: ActionRecord, executor: &dyn Executor) -> Dispatch {
        loop {
            match executor.execute(request(&record)).await {
                Ok(outcome) => return self.finish(&record, definite(outcome)).await,
                Err(lost) => {
                    match self
                        .after_lost_reply(&record, executor, lost.reason)
                        .await?
                    {
                        Next::Settled(r) => return Ok(r),
                        Next::Retry(r) => record = r,
                    }
                }
            }
        }
    }

    async fn resolve(
        &self,
        record: ActionRecord,
        executor: &dyn Executor,
        reason: String,
    ) -> Dispatch {
        match self.after_lost_reply(&record, executor, reason).await? {
            Next::Settled(r) => Ok(r),
            Next::Retry(r) => self.run(r, executor).await,
        }
    }

    async fn after_lost_reply(
        &self,
        record: &ActionRecord,
        executor: &dyn Executor,
        reason: String,
    ) -> Result<Next, StoreError> {
        match executor.readback(&record.effect_key).await {
            Readback::Found(outcome) => {
                Ok(Next::Settled(self.finish(record, definite(outcome)).await?))
            }
            readback => {
                if self.can_retry(record, executor) {
                    let (store, id, now) = (
                        self.store.clone(),
                        record.proposal.action_id.clone(),
                        self.now(),
                    );
                    return Ok(Next::Retry(
                        blocking(move || store.record_attempt(&id, now)).await?,
                    ));
                }
                let outcome = if readback == Readback::Absent {
                    Outcome::Failed {
                        reason: "absent after a lost reply".into(),
                    }
                } else {
                    Outcome::Unknown {
                        reason,
                        reconciliation_owner: self.reconciliation_owner.clone(),
                    }
                };
                Ok(Next::Settled(self.finish(record, outcome).await?))
            }
        }
    }

    fn can_retry(&self, record: &ActionRecord, executor: &dyn Executor) -> bool {
        let Idempotency::SameKey { window_ms } = executor.idempotency() else {
            return false;
        };
        let first = record.first_attempt_at_ms.unwrap_or(0);
        record.attempts < self.max_attempts && self.now().saturating_sub(first) <= window_ms
    }

    async fn finish(&self, record: &ActionRecord, outcome: Outcome) -> Dispatch {
        let (store, id, now) = (
            self.store.clone(),
            record.proposal.action_id.clone(),
            self.now(),
        );
        Ok(blocking(move || store.finish(&id, &outcome, now))
            .await?
            .record)
    }
}

enum Next {
    Settled(ActionRecord),
    Retry(ActionRecord),
}

fn definite(outcome: EffectOutcome) -> Outcome {
    match outcome {
        EffectOutcome::Succeeded {
            result,
            provider_ref,
        } => Outcome::Succeeded {
            result,
            provider_ref,
        },
        EffectOutcome::Rejected { reason } => Outcome::Failed { reason },
    }
}

fn request(record: &ActionRecord) -> EffectRequest {
    let p = &record.proposal;
    EffectRequest {
        action_id: p.action_id.clone(),
        tenant: p.scope.tenant.clone(),
        name: p.name.clone(),
        schema_version: p.schema_version,
        arguments: p.arguments.clone(),
        effect_key: record.effect_key.clone(),
        attempt: record.attempts,
    }
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, StoreError> + Send + 'static,
) -> Result<T, StoreError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| StoreError::Unavailable(format!("store task failed: {e}")))?
}

fn system_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}
