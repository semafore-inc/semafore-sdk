//! Checks that a [`StoreBackend`] is safe to hold durable actions, before anyone relies on it.
//!
//! [`check_backend`] takes `open`, which must return a new handle to the same database on
//! every call (as separate runtimes would connect), and runs two groups of checks:
//!
//! - storage: compare-and-set semantics, creation races, lost updates under contention,
//!   name binding races, and the expiry and unresolved indexes;
//! - D4 over [`DocStore`]: one claim across runtimes, one use per decision, session end
//!   against claims, owner fencing, expiry, intent changes, and records surviving a reconnect.
//!
//! Every key it writes starts with a fresh random prefix, so it can run against a database
//! that already holds data. It never deletes anything, and every document it writes is a
//! valid, empty session document (its own tenant, no pending actions), so a live store that
//! shares the database is not disturbed by what the kit leaves behind.

use crate::backend::{Saved, StoreBackend, Summary};
use crate::decision::{Decision, Verdict};
use crate::doc::SessionDoc;
use crate::docstore::DocStore;
use crate::store::{ActionStore, Outcome};
use crate::{ActionState, Policy, Proposal, Scope, propose};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Opens a new handle to the database under test.
pub type Open<'a> = &'a (dyn Fn() -> Arc<dyn StoreBackend> + Sync);

/// The result of one check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckResult {
    pub name: &'static str,
    /// `None` when it passed; otherwise what went wrong.
    pub failure: Option<String>,
}

/// All checks, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub checks: Vec<CheckResult>,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|c| c.failure.is_none())
    }

    pub fn failures(&self) -> Vec<String> {
        self.checks
            .iter()
            .filter_map(|c| c.failure.as_ref().map(|f| format!("{}: {f}", c.name)))
            .collect()
    }
}

type Check = fn(&Ctx<'_>) -> Result<(), String>;

const CHECKS: &[(&str, Check)] = &[
    ("load_missing_is_none", load_missing_is_none),
    ("create_only_once", create_only_once),
    ("update_needs_current_version", update_needs_current_version),
    (
        "no_lost_updates_across_handles",
        no_lost_updates_across_handles,
    ),
    ("reserve_binds_first_session", reserve_binds_first_session),
    ("reserve_race_has_one_winner", reserve_race_has_one_winner),
    ("expiry_index", expiry_index),
    ("unresolved_index", unresolved_index),
    (
        "d4_claim_once_across_runtimes",
        d4_claim_once_across_runtimes,
    ),
    ("d4_decision_used_once", d4_decision_used_once),
    ("d4_session_end_fences_claims", d4_session_end_fences_claims),
    ("d4_owner_fence", d4_owner_fence),
    ("d4_expiry_and_intent", d4_expiry_and_intent),
    ("d4_records_survive_reconnect", d4_records_survive_reconnect),
];

/// Runs every check against the database `open` connects to.
pub fn check_backend(open: Open<'_>) -> Report {
    let nonce = format!(
        "kit{}x{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    );
    let checks = CHECKS
        .iter()
        .map(|(name, check)| {
            let ctx = Ctx {
                open,
                prefix: format!("{nonce}-{name}-"),
            };
            let failure =
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&ctx))) {
                    Ok(Ok(())) => None,
                    Ok(Err(e)) => Some(e),
                    Err(p) => Some(
                        p.downcast_ref::<String>()
                            .cloned()
                            .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                            .unwrap_or_else(|| "panicked".into()),
                    ),
                };
            CheckResult { name, failure }
        })
        .collect();
    Report { checks }
}

struct Ctx<'a> {
    open: Open<'a>,
    prefix: String,
}

impl Ctx<'_> {
    fn key(&self, s: &str) -> String {
        format!("{}{s}", self.prefix)
    }

    fn store(&self) -> DocStore<Arc<dyn StoreBackend>> {
        DocStore::new((self.open)())
    }

    fn ours(&self, sessions: Vec<String>) -> Vec<String> {
        sessions
            .into_iter()
            .filter(|s| s.starts_with(&self.prefix))
            .collect()
    }

    fn proposal(&self, n: u32, deps: &[(&str, u64)], now: u64, ttl: u64) -> Proposal {
        propose(
            self.key(&format!("prop{n}")),
            self.key(&format!("act{n}")),
            self.key("sess"),
            Scope {
                tenant: self.key("tenant"),
                app: "kit".into(),
                revision: "r1".into(),
            },
            "kit_action",
            1,
            &serde_json::json!({"n": n}),
            deps.iter()
                .map(|(k, v)| ((*k).to_owned(), *v))
                .collect::<BTreeMap<_, _>>(),
            1,
            now,
            ttl,
        )
    }
}

macro_rules! ensure {
    ($cond:expr, $($msg:tt)+) => {
        if !$cond {
            return Err(format!($($msg)+));
        }
    };
}

fn e(err: impl std::fmt::Display) -> String {
    err.to_string()
}

/// A valid session document for `session` whose only content is `n`, so raw storage checks
/// leave nothing a live store could not read.
fn blank(session: &str, n: u64) -> Vec<u8> {
    let mut doc = SessionDoc::new(session);
    doc.intents.insert("kit".into(), n);
    serde_json::to_vec(&doc).expect("a session document serializes")
}

fn read_n(bytes: &[u8]) -> Result<u64, String> {
    let doc: SessionDoc = serde_json::from_slice(bytes).map_err(e)?;
    doc.intents
        .get("kit")
        .copied()
        .ok_or_else(|| "kit counter missing".into())
}

fn permit() -> Policy {
    Policy::Permit {
        policy_version: "kit".into(),
    }
}

// ---- storage ---------------------------------------------------------------------------------

fn load_missing_is_none(c: &Ctx<'_>) -> Result<(), String> {
    let b = (c.open)();
    ensure!(
        b.load(&c.key("none")).map_err(e)?.is_none(),
        "load of a missing document returned one"
    );
    ensure!(
        b.lookup(&c.key("none")).map_err(e)?.is_none(),
        "lookup of a missing name returned one"
    );
    let saved = b
        .save(
            &c.key("none"),
            Some(1),
            &blank(&c.key("none"), 0),
            &Summary::default(),
        )
        .map_err(e)?;
    ensure!(
        saved == Saved::Conflict,
        "updating a missing document succeeded"
    );
    Ok(())
}

fn create_only_once(c: &Ctx<'_>) -> Result<(), String> {
    let (a, b) = ((c.open)(), (c.open)());
    let s = c.key("doc");
    ensure!(
        a.save(&s, None, &blank(&s, 1), &Summary::default())
            .map_err(e)?
            == Saved::Ok,
        "first create failed"
    );
    ensure!(
        b.save(&s, None, &blank(&s, 2), &Summary::default())
            .map_err(e)?
            == Saved::Conflict,
        "a second create of the same document succeeded"
    );
    let got = b.load(&s).map_err(e)?.ok_or("created document missing")?;
    ensure!(
        got.version == 1 && read_n(&got.doc)? == 1,
        "created document read back at version {}",
        got.version
    );
    Ok(())
}

fn update_needs_current_version(c: &Ctx<'_>) -> Result<(), String> {
    let b = (c.open)();
    let s = c.key("doc");
    b.save(&s, None, &blank(&s, 1), &Summary::default())
        .map_err(e)?;
    ensure!(
        b.save(&s, Some(1), &blank(&s, 2), &Summary::default())
            .map_err(e)?
            == Saved::Ok,
        "update at the current version failed"
    );
    ensure!(
        b.save(&s, Some(1), &blank(&s, 99), &Summary::default())
            .map_err(e)?
            == Saved::Conflict,
        "an update at a stale version succeeded"
    );
    let got = b.load(&s).map_err(e)?.ok_or("document missing")?;
    ensure!(
        got.version == 2 && read_n(&got.doc)? == 2,
        "expected version 2 holding 2, read version {}",
        got.version
    );
    Ok(())
}

fn no_lost_updates_across_handles(c: &Ctx<'_>) -> Result<(), String> {
    const THREADS: usize = 4;
    const EACH: u64 = 25;
    let s = c.key("counter");
    (c.open)()
        .save(&s, None, &blank(&s, 0), &Summary::default())
        .map_err(e)?;
    // First a fixed interleaving, so a store that ignores versions fails whatever the timing:
    // two handles read the same version and both write against it; exactly one may win.
    let (a, b) = ((c.open)(), (c.open)());
    let seen_a = a.load(&s).map_err(e)?.ok_or("counter missing")?;
    let seen_b = b.load(&s).map_err(e)?.ok_or("counter missing")?;
    let first = a
        .save(&s, Some(seen_a.version), &blank(&s, 1), &Summary::default())
        .map_err(e)?;
    let second = b
        .save(&s, Some(seen_b.version), &blank(&s, 1), &Summary::default())
        .map_err(e)?;
    ensure!(
        first == Saved::Ok && second == Saved::Conflict,
        "two handles writing against version {} both got {first:?} / {second:?} (lost update)",
        seen_a.version
    );
    // Then real concurrency on top of that one increment.
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                let b = (c.open)();
                let s = s.clone();
                scope.spawn(move || -> Result<(), String> {
                    for _ in 0..EACH {
                        loop {
                            let cur = b.load(&s).map_err(e)?.ok_or("counter missing")?;
                            let next = blank(&s, read_n(&cur.doc)? + 1);
                            if b.save(&s, Some(cur.version), &next, &Summary::default())
                                .map_err(e)?
                                == Saved::Ok
                            {
                                break;
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        workers
            .into_iter()
            .try_for_each(|w| w.join().map_err(|_| "worker panicked".to_string())?)
    })?;
    let got = (c.open)().load(&s).map_err(e)?.ok_or("counter missing")?;
    let total = THREADS as u64 * EACH + 1;
    let n = read_n(&got.doc)?;
    ensure!(
        n == total && got.version == total + 1,
        "{total} increments from {THREADS} handles left {n} at version {} (lost updates)",
        got.version
    );
    Ok(())
}

fn reserve_binds_first_session(c: &Ctx<'_>) -> Result<(), String> {
    let b = (c.open)();
    let (name, s1, s2) = (c.key("name"), c.key("s1"), c.key("s2"));
    ensure!(
        b.reserve(&name, &s1).map_err(e)? == s1,
        "first reserve did not bind its session"
    );
    ensure!(
        b.reserve(&name, &s1).map_err(e)? == s1,
        "repeating a reserve changed the binding"
    );
    ensure!(
        b.reserve(&name, &s2).map_err(e)? == s1,
        "a second session took a bound name"
    );
    ensure!(
        b.lookup(&name).map_err(e)?.as_deref() == Some(s1.as_str()),
        "lookup disagrees with reserve"
    );
    Ok(())
}

fn reserve_race_has_one_winner(c: &Ctx<'_>) -> Result<(), String> {
    let name = c.key("contested");
    let results: Vec<String> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..8)
            .map(|i| {
                let b = (c.open)();
                let (name, me) = (name.clone(), c.key(&format!("s{i}")));
                scope.spawn(move || b.reserve(&name, &me).map_err(e))
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().map_err(|_| "worker panicked".to_string())?)
            .collect::<Result<_, _>>()
    })?;
    ensure!(
        results.windows(2).all(|w| w[0] == w[1]),
        "racing reserves saw different winners: {results:?}"
    );
    Ok(())
}

fn expiry_index(c: &Ctx<'_>) -> Result<(), String> {
    let b = (c.open)();
    let summary = |at: Option<u64>| Summary {
        tenant: Some(c.key("t")),
        next_expiry_ms: at,
        unresolved: false,
    };
    b.save(
        &c.key("a"),
        None,
        &blank(&c.key("a"), 0),
        &summary(Some(100)),
    )
    .map_err(e)?;
    b.save(
        &c.key("b"),
        None,
        &blank(&c.key("b"), 0),
        &summary(Some(200)),
    )
    .map_err(e)?;
    b.save(&c.key("c"), None, &blank(&c.key("c"), 0), &summary(None))
        .map_err(e)?;
    ensure!(
        c.ours(b.expiring(100).map_err(e)?).is_empty(),
        "expiring is not strictly before now"
    );
    ensure!(
        c.ours(b.expiring(150).map_err(e)?) == vec![c.key("a")],
        "expiring(150) should list only a"
    );
    b.save(&c.key("a"), Some(1), &blank(&c.key("a"), 0), &summary(None))
        .map_err(e)?;
    ensure!(
        c.ours(b.expiring(1_000).map_err(e)?) == vec![c.key("b")],
        "a cleared expiry still listed"
    );
    Ok(())
}

fn unresolved_index(c: &Ctx<'_>) -> Result<(), String> {
    let b = (c.open)();
    let (t1, t2) = (c.key("t1"), c.key("t2"));
    let summary = |t: &str, u: bool| Summary {
        tenant: Some(t.to_owned()),
        next_expiry_ms: None,
        unresolved: u,
    };
    b.save(
        &c.key("a"),
        None,
        &blank(&c.key("a"), 0),
        &summary(&t1, true),
    )
    .map_err(e)?;
    b.save(
        &c.key("b"),
        None,
        &blank(&c.key("b"), 0),
        &summary(&t2, true),
    )
    .map_err(e)?;
    b.save(
        &c.key("c"),
        None,
        &blank(&c.key("c"), 0),
        &summary(&t1, false),
    )
    .map_err(e)?;
    ensure!(
        b.unresolved(&t1).map_err(e)? == vec![c.key("a")],
        "unresolved(t1) should list only a"
    );
    b.save(
        &c.key("a"),
        Some(1),
        &blank(&c.key("a"), 0),
        &summary(&t1, false),
    )
    .map_err(e)?;
    ensure!(
        b.unresolved(&t1).map_err(e)?.is_empty(),
        "a settled session still listed"
    );
    Ok(())
}

// ---- D4 over DocStore --------------------------------------------------------------------------

fn d4_claim_once_across_runtimes(c: &Ctx<'_>) -> Result<(), String> {
    let s = c.store();
    s.take_ownership(&c.key("sess"), "rt", 0).map_err(e)?;
    for n in 0..20 {
        s.insert(&c.proposal(n, &[], 0, 60_000), &permit(), 0)
            .map_err(e)?;
    }
    let won: usize = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..3)
            .map(|_| {
                let s = c.store();
                scope.spawn(move || {
                    (0..20)
                        .filter(|n| s.claim(&c.key(&format!("act{n}")), "rt", 1).is_ok())
                        .count()
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().unwrap_or(usize::MAX))
            .sum()
    });
    ensure!(
        won == 20,
        "20 actions were claimed {won} times by three runtimes"
    );
    Ok(())
}

fn d4_decision_used_once(c: &Ctx<'_>) -> Result<(), String> {
    let s = c.store();
    s.take_ownership(&c.key("sess"), "rt", 0).map_err(e)?;
    let p = c.proposal(1, &[], 0, 60_000);
    s.insert(&p, &Policy::Confirm, 0).map_err(e)?;
    let d = Decision {
        decision_id: c.key("dec"),
        proposal_id: p.proposal_id.clone(),
        digest: p.digest.clone(),
        principal: "user".into(),
        tenant: p.scope.tenant.clone(),
        app: p.scope.app.clone(),
        revision: p.scope.revision.clone(),
        policy_version: "confirm".into(),
        verdict: Verdict::Approve,
        expires_at_ms: 60_000,
    };
    ensure!(
        !s.decide(&d, 1).map_err(e)?.duplicate,
        "first decision reported as duplicate"
    );
    ensure!(
        c.store().decide(&d, 2).map_err(e)?.duplicate,
        "repeated decision was applied again"
    );
    let mut other = d.clone();
    other.principal = "someone_else".into();
    let code = c.store().decide(&other, 3).err().map(|x| x.code());
    ensure!(
        code == Some("decision_conflict"),
        "a changed decision under the same ID gave {code:?}"
    );
    Ok(())
}

fn d4_session_end_fences_claims(c: &Ctx<'_>) -> Result<(), String> {
    let s = c.store();
    let sess = c.key("sess");
    s.take_ownership(&sess, "rt", 0).map_err(e)?;
    for n in 0..30 {
        s.insert(&c.proposal(n, &[], 0, 60_000), &permit(), 0)
            .map_err(e)?;
    }
    let (claimed, cancelled) = std::thread::scope(|scope| {
        let a = c.store();
        let claimer = scope.spawn(move || {
            (0..30)
                .filter(|n| a.claim(&c.key(&format!("act{n}")), "rt", 1).is_ok())
                .count()
        });
        let ended = c.store().end_session(&sess, "ended", 2).map(|v| v.len());
        (claimer.join().unwrap_or(usize::MAX), ended)
    });
    let cancelled = cancelled.map_err(e)?;
    ensure!(
        claimed + cancelled == 30,
        "claimed {claimed} + cancelled {cancelled} != 30"
    );
    let after = s.claim(&c.key("act0"), "rt", 3).err().map(|x| x.code());
    ensure!(
        matches!(after, Some("cancelled" | "already_claimed")),
        "claim after session end gave {after:?}"
    );
    ensure!(
        s.insert(&c.proposal(99, &[], 3, 60_000), &permit(), 3)
            .err()
            .map(|x| x.code())
            == Some("session_ended"),
        "a proposal after session end was accepted"
    );
    Ok(())
}

fn d4_owner_fence(c: &Ctx<'_>) -> Result<(), String> {
    let s = c.store();
    let sess = c.key("sess");
    ensure!(
        s.take_ownership(&sess, "rt-a", 0).map_err(e)? == 1,
        "first owner epoch is not 1"
    );
    s.insert(&c.proposal(1, &[], 0, 60_000), &permit(), 0)
        .map_err(e)?;
    ensure!(
        c.store().take_ownership(&sess, "rt-b", 1).map_err(e)? == 2,
        "a new owner did not advance the epoch"
    );
    let code = s.claim(&c.key("act1"), "rt-a", 2).err().map(|x| x.code());
    ensure!(
        code == Some("not_owner"),
        "the fenced owner's claim gave {code:?}"
    );
    ensure!(
        s.claim(&c.key("act1"), "rt-b", 2).is_ok(),
        "the new owner could not claim"
    );
    Ok(())
}

fn d4_expiry_and_intent(c: &Ctx<'_>) -> Result<(), String> {
    let s = c.store();
    let sess = c.key("sess");
    s.take_ownership(&sess, "rt", 0).map_err(e)?;
    s.insert(&c.proposal(1, &[], 0, 100), &permit(), 0)
        .map_err(e)?;
    s.insert(&c.proposal(2, &[("k", 1)], 0, 60_000), &permit(), 0)
        .map_err(e)?;
    let expired: Vec<_> = c.store().expire(500).map_err(e)?;
    ensure!(
        expired
            .iter()
            .any(|r| r.proposal.action_id == c.key("act1")),
        "expire(500) did not cancel an action that expired at 100"
    );
    let changed = c.store().bump_intent(&sess, "k", 2, 600).map_err(e)?;
    ensure!(
        changed.len() == 1 && changed[0].reason.as_deref() == Some("intent_changed"),
        "intent change cancelled {changed:?}"
    );
    let r = s.get(&c.key("act2")).map_err(e)?.ok_or("act2 missing")?;
    ensure!(
        r.state == ActionState::Cancelled,
        "act2 is {:?} after its intent changed",
        r.state
    );
    Ok(())
}

fn d4_records_survive_reconnect(c: &Ctx<'_>) -> Result<(), String> {
    {
        let s = c.store();
        s.take_ownership(&c.key("sess"), "rt", 0).map_err(e)?;
        s.insert(&c.proposal(1, &[], 0, 60_000), &permit(), 0)
            .map_err(e)?;
        s.claim(&c.key("act1"), "rt", 1).map_err(e)?;
        s.finish(
            &c.key("act1"),
            &Outcome::Unknown {
                reason: "reply lost".into(),
                reconciliation_owner: "ops".into(),
            },
            2,
        )
        .map_err(e)?;
    }
    let s = c.store();
    let r = s
        .get(&c.key("act1"))
        .map_err(e)?
        .ok_or("record lost across handles")?;
    ensure!(
        r.state == ActionState::Unknown,
        "record read back as {:?}",
        r.state
    );
    ensure!(
        r.proposal == c.proposal(1, &[], 0, 60_000),
        "proposal changed across handles"
    );
    let unresolved = s.unresolved(&c.key("tenant")).map_err(e)?;
    ensure!(
        unresolved.len() == 1,
        "unresolved lists {} actions, expected 1",
        unresolved.len()
    );
    Ok(())
}
