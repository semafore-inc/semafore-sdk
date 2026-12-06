//! The Plan 29 D4 failure matrix against the fake provider.
//!
//! Each test names the matrix row it covers. The oracle throughout: only the bound action
//! executes, at most once per effect key; a confirmed result matches the provider's record;
//! an effect nobody can read back stays visibly `unknown`.

mod support;

use semafore_actions::decision::Verdict;
use semafore_actions::fake::{FakeProvider, Fault};
use semafore_actions::store::{Outcome, SqliteStore};
use semafore_actions::{ActionState, ActionStore, Idempotency, Policy, StoreError};
use serde_json::json;
use std::sync::Arc;
use support::*;

fn code<T: std::fmt::Debug>(r: Result<T, StoreError>) -> &'static str {
    r.expect_err("expected a refusal").code()
}

// ---- authorization binds the exact action -------------------------------------------------

#[tokio::test]
async fn scoped_policy_runs_the_action_once() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    let p = proposal(1, &args(), &[], h.now());
    let t = h.store.insert(&p, &permit(), h.now()).unwrap();
    assert_eq!(t.record.state, ActionState::Authorized);
    let done = h.engine.dispatch("act_1", &fx).await.unwrap();
    assert_eq!(done.state, ActionState::Succeeded);
    assert_eq!(fx.applied(&done.effect_key), 1);
    assert_eq!(
        done.result,
        fx.effect(&done.effect_key),
        "result matches the provider"
    );
    assert_eq!(fx.calls()[0].arguments, args());
    // Dispatching again never repeats the effect.
    assert_eq!(
        code(h.engine.dispatch("act_1", &fx).await),
        "already_claimed"
    );
    assert_eq!(fx.calls().len(), 1);
}

#[tokio::test]
async fn changed_arguments_need_a_new_proposal_and_decision() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    let p = proposal(1, &args(), &[], h.now());
    h.store.insert(&p, &Policy::Confirm, h.now()).unwrap();
    // The same proposal ID with other arguments is refused; repeating it is a duplicate.
    let changed = proposal(
        1,
        &json!({"table": 5, "guests": 2, "time": "19:30"}),
        &[],
        h.now(),
    );
    assert_eq!(
        code(h.store.insert(&changed, &Policy::Confirm, h.now())),
        "proposal_conflict"
    );
    assert!(
        h.store
            .insert(&p, &Policy::Confirm, h.now())
            .unwrap()
            .duplicate
    );
    // A decision signed for other arguments does not authorize this proposal.
    let mut wrong = decision(&p, "dec_1", Verdict::Approve, h.now() + TTL);
    wrong.digest = changed.digest.clone();
    let wrong = verifier().verify(&token(&wrong), h.now()).unwrap();
    assert_eq!(code(h.store.decide(&wrong, h.now())), "digest_mismatch");
    let mut other_app = decision(&p, "dec_2", Verdict::Approve, h.now() + TTL);
    other_app.app = "app_2".into();
    assert_eq!(code(h.store.decide(&other_app, h.now())), "scope_mismatch");
    // Not authorized yet: no dispatch.
    assert_eq!(
        code(h.engine.dispatch("act_1", &fx).await),
        "not_authorized"
    );
    // The exact decision authorizes it, and only the bound arguments run.
    let ok = verifier()
        .verify(
            &token(&decision(&p, "dec_3", Verdict::Approve, h.now() + TTL)),
            h.now(),
        )
        .unwrap();
    let t = h.store.decide(&ok, h.now()).unwrap();
    assert_eq!(t.record.state, ActionState::Authorized);
    let done = h.engine.dispatch("act_1", &fx).await.unwrap();
    assert_eq!(done.state, ActionState::Succeeded);
    assert_eq!(fx.calls().len(), 1);
    assert_eq!(fx.calls()[0].arguments, args());
}

#[tokio::test]
async fn rejection_cancels() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    let p = proposal(1, &args(), &[], h.now());
    h.store.insert(&p, &Policy::Confirm, h.now()).unwrap();
    let t = h
        .store
        .decide(
            &decision(&p, "dec_1", Verdict::Reject, h.now() + TTL),
            h.now(),
        )
        .unwrap();
    assert_eq!(
        (t.record.state, t.record.reason.as_deref()),
        (ActionState::Cancelled, Some("rejected"))
    );
    assert_eq!(code(h.engine.dispatch("act_1", &fx).await), "cancelled");
    assert!(fx.calls().is_empty());
}

// ---- end, expiry, revocation or intent change before the claim ----------------------------

#[tokio::test]
async fn expiry_before_claim_fences_dispatch() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    let p = proposal(1, &args(), &[], h.now());
    h.store.insert(&p, &Policy::Confirm, h.now()).unwrap();
    let d = decision(&p, "dec_1", Verdict::Approve, h.now() + TTL);
    h.store.decide(&d, h.now()).unwrap();
    h.advance(TTL + 1);
    assert_eq!(code(h.engine.dispatch("act_1", &fx).await), "expired");
    let r = h.store.get("act_1").unwrap().unwrap();
    assert_eq!(
        (r.state, r.reason.as_deref()),
        (ActionState::Cancelled, Some("expired"))
    );
    assert!(fx.calls().is_empty());
    // An expired decision token is refused before it reaches the store.
    assert!(verifier().verify(&token(&d), h.now()).is_err());
    // A proposal that expired while awaiting confirmation is cancelled by the sweep, and a
    // decision for it is refused.
    let p2 = proposal(2, &args(), &[], h.now());
    h.store.insert(&p2, &Policy::Confirm, h.now()).unwrap();
    h.advance(TTL + 1);
    assert_eq!(h.store.expire(h.now()).unwrap().len(), 1);
    let late = decision(&p2, "dec_2", Verdict::Approve, h.now() + TTL);
    assert_eq!(
        code(h.store.decide(&late, h.now())),
        "not_awaiting_confirmation"
    );
}

#[tokio::test]
async fn revocation_before_claim_cancels_and_after_claim_is_reported() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    let t = h.store.cancel("act_1", "revoked", h.now()).unwrap();
    assert_eq!(t.record.state, ActionState::Cancelled);
    assert_eq!(code(h.engine.dispatch("act_1", &fx).await), "cancelled");
    assert!(fx.calls().is_empty());

    // After the claim the effect may happen: the revocation is recorded, not obeyed blindly.
    h.store
        .insert(&proposal(2, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    let claim = h.store.claim("act_2", OWNER, h.now()).unwrap();
    let refused = h.store.cancel("act_2", "revoked", h.now()).unwrap_err();
    assert_eq!(refused.code(), "already_claimed");
    let StoreError::Refused {
        record: Some(r), ..
    } = refused
    else {
        panic!()
    };
    assert!(r.revoke_requested && r.state == ActionState::Executing);
    // The in-flight call completes and its true outcome is kept.
    let done = h
        .engine
        .reconcile(&claim.record.proposal.action_id, &fx)
        .await
        .unwrap();
    assert_eq!(
        done.state,
        ActionState::Failed,
        "never called, readback says absent"
    );
    assert!(done.revoke_requested);
}

#[tokio::test]
async fn intent_change_before_claim_cancels() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    h.store
        .insert(
            &proposal(1, &args(), &[("booking.intent", 3)], h.now()),
            &permit(),
            h.now(),
        )
        .unwrap();
    h.store
        .insert(
            &proposal(2, &args(), &[("other", 1)], h.now()),
            &permit(),
            h.now(),
        )
        .unwrap();
    // The same version changes nothing; a newer one cancels only dependents.
    assert!(
        h.store
            .bump_intent(SESSION, "booking.intent", 3, h.now())
            .unwrap()
            .is_empty()
    );
    let cancelled = h
        .store
        .bump_intent(SESSION, "booking.intent", 4, h.now())
        .unwrap();
    assert_eq!(cancelled.len(), 1);
    assert_eq!(cancelled[0].reason.as_deref(), Some("intent_changed"));
    assert_eq!(code(h.engine.dispatch("act_1", &fx).await), "cancelled");
    assert_eq!(
        h.engine.dispatch("act_2", &fx).await.unwrap().state,
        ActionState::Succeeded
    );
    // A proposal written from an older reading after the change is fenced at claim time.
    h.store
        .insert(
            &proposal(3, &args(), &[("booking.intent", 3)], h.now()),
            &permit(),
            h.now(),
        )
        .unwrap();
    assert_eq!(
        code(h.engine.dispatch("act_3", &fx).await),
        "intent_changed"
    );
    assert_eq!(fx.calls().len(), 1);
}

#[tokio::test]
async fn session_end_fences_new_work_but_committed_effects_reconcile() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    h.store
        .insert(&proposal(2, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    let claimed = h.store.claim("act_2", OWNER, h.now()).unwrap();
    let cancelled = h
        .store
        .end_session(SESSION, "session_ended", h.now())
        .unwrap();
    assert_eq!(
        cancelled
            .iter()
            .map(|r| r.proposal.action_id.as_str())
            .collect::<Vec<_>>(),
        ["act_1"]
    );
    assert!(
        h.store
            .end_session(SESSION, "again", h.now())
            .unwrap()
            .is_empty(),
        "repeat end keeps the outcome"
    );
    assert_eq!(code(h.engine.dispatch("act_1", &fx).await), "cancelled");
    assert_eq!(
        code(
            h.store
                .insert(&proposal(3, &args(), &[], h.now()), &permit(), h.now())
        ),
        "session_ended"
    );
    assert_eq!(
        code(h.store.take_ownership(SESSION, "rt-b", h.now())),
        "session_ended"
    );
    // The claimed action survives the close and settles.
    fx.fail_next(Fault::LoseReplyAfterEffect);
    let lost = fx.execute_for_test(&claimed.record).await;
    assert!(lost.is_err());
    let done = h.engine.reconcile("act_2", &fx).await.unwrap();
    assert_eq!(done.state, ActionState::Succeeded);
    assert_eq!(fx.applied(&done.effect_key), 1);
}

// ---- reply lost or executor crashes -------------------------------------------------------

#[tokio::test]
async fn lost_reply_resolved_by_readback() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    fx.fail_next(Fault::LoseReplyAfterEffect);
    let done = h.engine.dispatch("act_1", &fx).await.unwrap();
    assert_eq!(done.state, ActionState::Succeeded);
    assert_eq!(done.result, fx.effect(&done.effect_key));
    assert_eq!((fx.applied(&done.effect_key), fx.calls().len()), (1, 1));
}

#[tokio::test]
async fn lost_reply_without_readback_or_idempotency_stays_unknown() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    fx.set_readback(false);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    fx.fail_next(Fault::LoseReplyAfterEffect);
    let r = h.engine.dispatch("act_1", &fx).await.unwrap();
    assert_eq!(r.state, ActionState::Unknown);
    assert_eq!(r.reconciliation_owner.as_deref(), Some(RECONCILER));
    assert_eq!(r.reason.as_deref(), Some("reply lost"));
    assert_eq!(
        fx.calls().len(),
        1,
        "no retry without demonstrated idempotency"
    );
    assert_eq!(
        h.store.unresolved("tenant_1").unwrap().len(),
        1,
        "visible until reconciled"
    );
    // Still unavailable: stays unknown. Once readback returns, it settles to the truth.
    assert_eq!(
        h.engine.reconcile("act_1", &fx).await.unwrap().state,
        ActionState::Unknown
    );
    fx.set_readback(true);
    let settled = h.engine.reconcile("act_1", &fx).await.unwrap();
    assert_eq!(settled.state, ActionState::Succeeded);
    assert_eq!(fx.calls().len(), 1);
    assert!(h.store.unresolved("tenant_1").unwrap().is_empty());
}

#[tokio::test]
async fn failure_only_when_the_effect_is_definitely_absent() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    fx.fail_next(Fault::LoseReplyBeforeEffect);
    let r = h.engine.dispatch("act_1", &fx).await.unwrap();
    assert_eq!(
        (r.state, r.reason.as_deref()),
        (ActionState::Failed, Some("absent after a lost reply"))
    );
    // A provider rejection is definite too.
    h.store
        .insert(&proposal(2, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    fx.fail_next(Fault::Reject("table taken".into()));
    let r = h.engine.dispatch("act_2", &fx).await.unwrap();
    assert_eq!(
        (r.state, r.reason.as_deref()),
        (ActionState::Failed, Some("table taken"))
    );
    assert_eq!(fx.applied(&r.effect_key), 0);
}

#[tokio::test]
async fn idempotent_provider_is_retried_with_the_same_key_inside_its_window() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::SameKey { window_ms: 5_000 });
    fx.set_readback(false);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    fx.fail_next(Fault::LoseReplyAfterEffect);
    fx.fail_next(Fault::LoseReplyBeforeEffect);
    let r = h.engine.dispatch("act_1", &fx).await.unwrap();
    assert_eq!(r.state, ActionState::Succeeded);
    let calls = fx.calls();
    assert_eq!(
        calls.iter().map(|c| c.attempt).collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert!(
        calls.iter().all(|c| c.effect_key == r.effect_key),
        "a new key never substitutes"
    );
    assert_eq!(
        fx.applied(&r.effect_key),
        1,
        "the retries had no second effect"
    );
    assert_eq!(r.attempts, 3);
}

#[tokio::test]
async fn no_retry_outside_the_idempotency_window() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::SameKey { window_ms: 5_000 });
    fx.set_readback(false);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    h.store.claim("act_1", OWNER, h.now()).unwrap();
    // The runtime crashed after the claim; reconciliation comes after the window.
    h.advance(5_001);
    let r = h.engine.reconcile("act_1", &fx).await.unwrap();
    assert_eq!(r.state, ActionState::Unknown);
    assert!(fx.calls().is_empty());
}

#[tokio::test]
async fn crash_after_claim_is_settled_by_readback() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    h.store
        .insert(&proposal(2, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    // act_1 crashed before calling; act_2 crashed after the provider applied it.
    h.store.claim("act_1", OWNER, h.now()).unwrap();
    let c2 = h.store.claim("act_2", OWNER, h.now()).unwrap();
    fx.fail_next(Fault::LoseReplyAfterEffect);
    let _ = fx.execute_for_test(&c2.record).await;
    // A fresh runtime reconciles everything unresolved for the tenant.
    let fresh = engine(h.store.clone(), "rt-b", &h.clock);
    let mut states = Vec::new();
    for r in h.store.unresolved("tenant_1").unwrap() {
        states.push(
            fresh
                .reconcile(&r.proposal.action_id, &fx)
                .await
                .unwrap()
                .state,
        );
    }
    assert_eq!(states, [ActionState::Failed, ActionState::Succeeded]);
    assert_eq!(
        fx.calls().len(),
        1,
        "reconciliation reads back, it does not re-execute"
    );
}

// ---- runtime or client gone; owner turnover --------------------------------------------------

#[tokio::test]
async fn a_newer_owner_fences_the_old_runtime() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    assert_eq!(
        h.store.take_ownership(SESSION, OWNER, h.now()).unwrap(),
        1,
        "same owner keeps its epoch"
    );
    assert_eq!(h.store.take_ownership(SESSION, "rt-b", h.now()).unwrap(), 2);
    assert_eq!(code(h.engine.dispatch("act_1", &fx).await), "not_owner");
    assert!(fx.calls().is_empty());
    let b = engine(h.store.clone(), "rt-b", &h.clock);
    assert_eq!(
        b.dispatch("act_1", &fx).await.unwrap().state,
        ActionState::Succeeded
    );
}

#[tokio::test]
async fn store_outage_fails_closed() {
    let flaky = Arc::new(Flaky::new());
    let h = Harness::with_store(flaky.clone());
    let fx = FakeProvider::new(Idempotency::None);
    h.store
        .insert(&proposal(1, &args(), &[], h.now()), &permit(), h.now())
        .unwrap();
    flaky.set_down(true);
    assert_eq!(
        code(h.engine.dispatch("act_1", &fx).await),
        "store_unavailable"
    );
    assert!(fx.calls().is_empty());
    flaky.set_down(false);
    assert_eq!(
        h.engine.dispatch("act_1", &fx).await.unwrap().state,
        ActionState::Succeeded
    );
}

// ---- duplicate or conflicting decisions ----------------------------------------------------

#[tokio::test]
async fn one_decision_is_consumed_once() {
    let h = Harness::new();
    let fx = FakeProvider::new(Idempotency::None);
    let p = proposal(1, &args(), &[], h.now());
    h.store.insert(&p, &Policy::Confirm, h.now()).unwrap();
    let d = decision(&p, "dec_1", Verdict::Approve, h.now() + TTL);
    assert!(!h.store.decide(&d, h.now()).unwrap().duplicate);
    let again = h.store.decide(&d, h.now()).unwrap();
    assert!(again.duplicate && again.record.state == ActionState::Authorized);
    let mut mutated = d.clone();
    mutated.principal = "someone_else".into();
    assert_eq!(code(h.store.decide(&mutated, h.now())), "decision_conflict");
    let second = decision(&p, "dec_2", Verdict::Reject, h.now() + TTL);
    assert_eq!(
        code(h.store.decide(&second, h.now())),
        "not_awaiting_confirmation"
    );
    let done = h.engine.dispatch("act_1", &fx).await.unwrap();
    assert_eq!(done.state, ActionState::Succeeded);
    assert!(
        matches!(done.authorization, Some(semafore_actions::Authorization::Decision { ref decision_id, .. }) if decision_id == "dec_1")
    );
}

#[test]
fn concurrent_runtimes_claim_once() {
    let open = shared_database("race");
    let (a, b) = (open(), open());
    a.take_ownership(SESSION, OWNER, 0).unwrap();
    for n in 0..50 {
        a.insert(&proposal(n, &args(), &[], 0), &permit(), 0)
            .unwrap();
    }
    let race = |s: Arc<dyn ActionStore>| {
        std::thread::spawn(move || {
            (0..50)
                .filter(|n| s.claim(&format!("act_{n}"), OWNER, 1).is_ok())
                .count()
        })
    };
    let (ta, tb) = (race(a.clone()), race(b));
    let won = ta.join().unwrap() + tb.join().unwrap();
    assert_eq!(
        won, 50,
        "every action claimed exactly once across both runtimes"
    );
}

#[test]
fn records_survive_a_restart() {
    let open = shared_database("restart");
    {
        let s = open();
        s.take_ownership(SESSION, OWNER, 0).unwrap();
        s.insert(&proposal(1, &args(), &[("k", 1)], 0), &permit(), 0)
            .unwrap();
        s.claim("act_1", OWNER, 1).unwrap();
        s.finish(
            "act_1",
            &Outcome::Unknown {
                reason: "reply lost".into(),
                reconciliation_owner: RECONCILER.into(),
            },
            2,
        )
        .unwrap();
    }
    let s = open();
    let r = s.get("act_1").unwrap().unwrap();
    assert_eq!(r.state, ActionState::Unknown);
    assert_eq!(r.proposal, proposal(1, &args(), &[("k", 1)], 0));
    assert_eq!(s.unresolved("tenant_1").unwrap().len(), 1);
    assert_eq!(
        s.claim("act_1", OWNER, 3).unwrap_err().code(),
        "already_claimed"
    );
}

// ---- helpers ---------------------------------------------------------------------------------

trait ExecuteForTest {
    async fn execute_for_test(&self, record: &semafore_actions::ActionRecord) -> Result<(), ()>;
}

impl ExecuteForTest for FakeProvider {
    /// Calls the provider directly, as a runtime would just before crashing.
    async fn execute_for_test(&self, record: &semafore_actions::ActionRecord) -> Result<(), ()> {
        use semafore_actions::{EffectRequest, Executor};
        let p = &record.proposal;
        self.execute(EffectRequest {
            action_id: p.action_id.clone(),
            tenant: p.scope.tenant.clone(),
            name: p.name.clone(),
            schema_version: p.schema_version,
            arguments: p.arguments.clone(),
            effect_key: record.effect_key.clone(),
            attempt: record.attempts,
        })
        .await
        .map(drop)
        .map_err(drop)
    }
}

/// A store that can be made unavailable.
#[derive(Default)]
struct Flaky {
    inner: Option<SqliteStore>,
    down: std::sync::atomic::AtomicBool,
}

impl Flaky {
    fn new() -> Self {
        Self {
            inner: Some(SqliteStore::in_memory().unwrap()),
            down: Default::default(),
        }
    }

    fn set_down(&self, down: bool) {
        self.down.store(down, std::sync::atomic::Ordering::SeqCst);
    }

    fn store(&self) -> Result<&SqliteStore, StoreError> {
        if self.down.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(StoreError::Unavailable("database is locked".into()));
        }
        Ok(self.inner.as_ref().expect("built with new"))
    }
}

macro_rules! delegate {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {
        impl ActionStore for Flaky {
            $(fn $name(&self, $($arg: $ty),*) -> $ret { self.store()?.$name($($arg),*) })*
        }
    };
}

delegate! {
    take_ownership(session_id: &str, owner: &str, now_ms: u64) -> Result<u64, StoreError>;
    insert(proposal: &semafore_actions::Proposal, policy: &Policy, now_ms: u64) -> Result<semafore_actions::Transition, StoreError>;
    decide(decision: &semafore_actions::Decision, now_ms: u64) -> Result<semafore_actions::Transition, StoreError>;
    claim(action_id: &str, owner: &str, now_ms: u64) -> Result<semafore_actions::Claim, StoreError>;
    record_attempt(action_id: &str, now_ms: u64) -> Result<semafore_actions::ActionRecord, StoreError>;
    finish(action_id: &str, outcome: &Outcome, now_ms: u64) -> Result<semafore_actions::Transition, StoreError>;
    cancel(action_id: &str, reason: &str, now_ms: u64) -> Result<semafore_actions::Transition, StoreError>;
    end_session(session_id: &str, reason: &str, now_ms: u64) -> Result<Vec<semafore_actions::ActionRecord>, StoreError>;
    bump_intent(session_id: &str, key: &str, version: u64, now_ms: u64) -> Result<Vec<semafore_actions::ActionRecord>, StoreError>;
    expire(now_ms: u64) -> Result<Vec<semafore_actions::ActionRecord>, StoreError>;
    get(action_id: &str) -> Result<Option<semafore_actions::ActionRecord>, StoreError>;
    by_proposal(proposal_id: &str) -> Result<Option<semafore_actions::ActionRecord>, StoreError>;
    session_actions(session_id: &str) -> Result<Vec<semafore_actions::ActionRecord>, StoreError>;
    unresolved(tenant: &str) -> Result<Vec<semafore_actions::ActionRecord>, StoreError>;
}
