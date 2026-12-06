//! A fake effect provider with injectable faults, for the D4 failure matrix and for
//! developers testing their own action wiring.

use crate::engine::{
    BoxFuture, EffectError, EffectOutcome, EffectRequest, Executor, Idempotency, Readback,
};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// What the next call does wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The provider refuses the request; no effect.
    Reject(String),
    /// The effect happens, then the reply is lost.
    LoseReplyAfterEffect,
    /// The request is lost before the provider sees it; no effect.
    LoseReplyBeforeEffect,
}

#[derive(Default)]
struct State {
    /// Effects as the provider records them, by effect key.
    effects: HashMap<String, Value>,
    /// How many times each key's effect was applied (more than 1 is a duplicate effect).
    applied: HashMap<String, u32>,
    calls: Vec<EffectRequest>,
    faults: VecDeque<Fault>,
}

/// An in-memory provider. Effects are keyed by the request's effect key.
pub struct FakeProvider {
    state: Mutex<State>,
    idempotency: Idempotency,
    readback: AtomicBool,
}

impl FakeProvider {
    /// A provider with readback on.
    pub fn new(idempotency: Idempotency) -> Self {
        Self {
            state: Mutex::default(),
            idempotency,
            readback: AtomicBool::new(true),
        }
    }

    /// Queues a fault for the next call.
    pub fn fail_next(&self, fault: Fault) {
        self.lock().faults.push_back(fault);
    }

    /// Turns authoritative readback on or off.
    pub fn set_readback(&self, available: bool) {
        self.readback.store(available, Ordering::SeqCst);
    }

    /// How many times the effect for `key` happened.
    pub fn applied(&self, key: &str) -> u32 {
        self.lock().applied.get(key).copied().unwrap_or(0)
    }

    /// The provider's record for `key`.
    pub fn effect(&self, key: &str) -> Option<Value> {
        self.lock().effects.get(key).cloned()
    }

    /// Every request received, in order.
    pub fn calls(&self) -> Vec<EffectRequest> {
        self.lock().calls.clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn apply(state: &mut State, idempotency: Idempotency, request: &EffectRequest) -> Value {
        let key = &request.effect_key;
        if matches!(idempotency, Idempotency::SameKey { .. })
            && let Some(existing) = state.effects.get(key)
        {
            return existing.clone();
        }
        *state.applied.entry(key.clone()).or_default() += 1;
        let n = state.applied.values().sum::<u32>();
        let result = json!({"applied": request.arguments, "provider_ref": format!("fx-{n}")});
        state.effects.insert(key.clone(), result.clone());
        result
    }
}

fn succeeded(result: Value) -> EffectOutcome {
    let provider_ref = result["provider_ref"].as_str().map(str::to_owned);
    EffectOutcome::Succeeded {
        result,
        provider_ref,
    }
}

impl Executor for FakeProvider {
    fn execute(&self, request: EffectRequest) -> BoxFuture<'_, Result<EffectOutcome, EffectError>> {
        let mut state = self.lock();
        state.calls.push(request.clone());
        let out = match state.faults.pop_front() {
            Some(Fault::Reject(reason)) => Ok(EffectOutcome::Rejected { reason }),
            Some(Fault::LoseReplyBeforeEffect) => Err(EffectError {
                reason: "request lost".into(),
            }),
            Some(Fault::LoseReplyAfterEffect) => {
                Self::apply(&mut state, self.idempotency, &request);
                Err(EffectError {
                    reason: "reply lost".into(),
                })
            }
            None => Ok(succeeded(Self::apply(
                &mut state,
                self.idempotency,
                &request,
            ))),
        };
        Box::pin(async move { out })
    }

    fn readback(&self, effect_key: &str) -> BoxFuture<'_, Readback> {
        let out = if !self.readback.load(Ordering::SeqCst) {
            Readback::Unavailable
        } else {
            match self.lock().effects.get(effect_key) {
                Some(result) => Readback::Found(succeeded(result.clone())),
                None => Readback::Absent,
            }
        };
        Box::pin(async move { out })
    }

    fn idempotency(&self) -> Idempotency {
        self.idempotency
    }
}
