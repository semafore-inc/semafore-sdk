//! Random interleavings of decisions, fences, faults, dispatches and reconciliation never run
//! an effect twice, never run one without authority, and never call a fenced action.

mod support;

use proptest::prelude::*;
use semafore_actions::decision::Verdict;
use semafore_actions::fake::{FakeProvider, Fault};
use semafore_actions::{ActionState, Idempotency, Policy};
use support::*;

#[derive(Clone, Debug)]
enum Op {
    Approve,
    Reject,
    Cancel,
    EndSession,
    BumpIntent,
    Advance(u64),
    Fault(u8),
    Readback(bool),
    Dispatch,
    Reconcile,
    TakeOver,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        3 => Just(Op::Approve),
        1 => Just(Op::Reject),
        1 => Just(Op::Cancel),
        1 => Just(Op::EndSession),
        1 => Just(Op::BumpIntent),
        1 => (0u64..40_000).prop_map(Op::Advance),
        1 => (0u8..3).prop_map(Op::Fault),
        1 => any::<bool>().prop_map(Op::Readback),
        4 => Just(Op::Dispatch),
        2 => Just(Op::Reconcile),
        1 => Just(Op::TakeOver),
    ]
}

fn run(confirm: bool, idempotent: bool, ops: Vec<Op>) -> Result<(), TestCaseError> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async move {
        let h = Harness::new();
        let fx = FakeProvider::new(if idempotent {
            Idempotency::SameKey { window_ms: 10_000 }
        } else {
            Idempotency::None
        });
        let p = proposal(1, &args(), &[("intent", 1)], h.now());
        let policy = if confirm { Policy::Confirm } else { permit() };
        h.store.insert(&p, &policy, h.now()).unwrap();
        let mut owner = engine(h.store.clone(), OWNER, &h.clock);
        let mut decided = !confirm;
        let mut fenced_before_claim = false;
        let mut intent = 1;
        for (i, op) in ops.into_iter().enumerate() {
            let before = h.store.get("act_1").unwrap().unwrap().state;
            match op {
                Op::Approve | Op::Reject => {
                    let verdict = if matches!(op, Op::Approve) {
                        Verdict::Approve
                    } else {
                        Verdict::Reject
                    };
                    let d = decision(&p, &format!("dec_{i}"), verdict, h.now() + TTL);
                    if h.store.decide(&d, h.now()).is_ok() && verdict == Verdict::Approve {
                        decided = true;
                    }
                }
                Op::Cancel => {
                    let _ = h.store.cancel("act_1", "revoked", h.now());
                }
                Op::EndSession => {
                    let _ = h.store.end_session(SESSION, "ended", h.now());
                }
                Op::BumpIntent => {
                    intent += 1;
                    let _ = h.store.bump_intent(SESSION, "intent", intent, h.now());
                }
                Op::Advance(ms) => h.advance(ms),
                Op::Fault(0) => fx.fail_next(Fault::LoseReplyAfterEffect),
                Op::Fault(1) => fx.fail_next(Fault::LoseReplyBeforeEffect),
                Op::Fault(_) => fx.fail_next(Fault::Reject("no".into())),
                Op::Readback(on) => fx.set_readback(on),
                Op::Dispatch => {
                    let _ = owner.dispatch("act_1", &fx).await;
                }
                Op::Reconcile => {
                    let _ = owner.reconcile("act_1", &fx).await;
                }
                Op::TakeOver => {
                    let next = if i % 2 == 0 { "rt-b" } else { OWNER };
                    if h.store.take_ownership(SESSION, next, h.now()).is_ok() {
                        owner = engine(h.store.clone(), next, &h.clock);
                    }
                }
            }
            let after = h.store.get("act_1").unwrap().unwrap();
            if before.before_claim() && after.state == ActionState::Cancelled {
                fenced_before_claim = true;
            }
            let key = &after.effect_key;
            let calls = fx.calls().len();
            prop_assert!(fx.applied(key) <= 1, "effect applied twice");
            if calls > 0 {
                prop_assert!(decided, "called without authorization");
                prop_assert!(
                    !fenced_before_claim,
                    "called after a fence before its claim"
                );
            }
            if !idempotent {
                prop_assert!(calls <= 1, "a non-idempotent provider was retried");
            }
            if after.state == ActionState::Succeeded {
                prop_assert_eq!(
                    after.result.clone(),
                    fx.effect(key),
                    "result differs from provider"
                );
            }
            if after.state == ActionState::Failed && fx.applied(key) == 1 {
                prop_assert!(false, "recorded failed although the effect happened");
            }
            if after.state.is_final() {
                prop_assert!(
                    !(before.is_final() && before != after.state),
                    "final state changed"
                );
            }
        }
        Ok(())
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn d4_invariants_hold(
        confirm in any::<bool>(),
        idempotent in any::<bool>(),
        ops in prop::collection::vec(op(), 1..25),
    ) {
        run(confirm, idempotent, ops)?;
    }
}
