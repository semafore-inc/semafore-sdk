//! Shared fixtures for the D4 tests.
#![allow(dead_code)]

use semafore_actions::decision::{Decision, DecisionVerifier, Verdict, public_key, sign};
use semafore_actions::store::SqliteStore;
use semafore_actions::{ActionStore, Engine, Policy, Proposal, Scope, propose};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const SECRET: [u8; 32] = [42; 32];
pub const SESSION: &str = "sess_1";
pub const OWNER: &str = "rt-a";
pub const RECONCILER: &str = "ops-queue";
pub const TTL: u64 = 60_000;

pub fn scope() -> Scope {
    Scope {
        tenant: "tenant_1".into(),
        app: "app_1".into(),
        revision: "rev_1".into(),
    }
}

pub fn args() -> Value {
    json!({"table": 4, "guests": 2, "time": "19:30"})
}

pub fn proposal(n: u32, arguments: &Value, deps: &[(&str, u64)], now: u64) -> Proposal {
    propose(
        format!("prop_{n}"),
        format!("act_{n}"),
        SESSION,
        scope(),
        "book_table",
        1,
        arguments,
        deps.iter()
            .map(|(k, v)| ((*k).to_owned(), *v))
            .collect::<BTreeMap<_, _>>(),
        7,
        now,
        TTL,
    )
}

pub fn decision(p: &Proposal, id: &str, verdict: Verdict, expires_at_ms: u64) -> Decision {
    Decision {
        decision_id: id.into(),
        proposal_id: p.proposal_id.clone(),
        digest: p.digest.clone(),
        principal: "user_9".into(),
        tenant: p.scope.tenant.clone(),
        app: p.scope.app.clone(),
        revision: p.scope.revision.clone(),
        policy_version: "confirm-v1".into(),
        verdict,
        expires_at_ms,
    }
}

pub fn verifier() -> DecisionVerifier {
    DecisionVerifier::from_config(&format!("backend-1={}", public_key(&SECRET))).unwrap()
}

pub fn token(d: &Decision) -> String {
    sign(d, "backend-1", &SECRET).unwrap()
}

pub fn permit() -> Policy {
    Policy::Permit {
        policy_version: "permit-small-v1".into(),
    }
}

/// A store, a manual clock and an engine owning [`SESSION`] as [`OWNER`].
pub struct Harness {
    pub store: Arc<dyn ActionStore>,
    pub clock: Arc<AtomicU64>,
    pub engine: Engine,
}

impl Harness {
    pub fn new() -> Self {
        Self::with_store(fresh_store())
    }

    pub fn with_store(store: Arc<dyn ActionStore>) -> Self {
        let clock = Arc::new(AtomicU64::new(1_000));
        store.take_ownership(SESSION, OWNER, 1_000).unwrap();
        let engine = engine(store.clone(), OWNER, &clock);
        Self {
            store,
            clock,
            engine,
        }
    }

    pub fn now(&self) -> u64 {
        self.clock.load(Ordering::SeqCst)
    }

    pub fn advance(&self, ms: u64) {
        self.clock.fetch_add(ms, Ordering::SeqCst);
    }
}

pub fn engine(store: Arc<dyn ActionStore>, owner: &str, clock: &Arc<AtomicU64>) -> Engine {
    let c = clock.clone();
    Engine::new(store, owner, RECONCILER).with_clock(Arc::new(move || c.load(Ordering::SeqCst)))
}

/// A fresh database file path under the system temp directory.
pub fn temp_db(name: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "semafore-actions-{}-{name}-{n}.sqlite",
        std::process::id()
    ));
    for suffix in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(format!("{}{suffix}", path.display()));
    }
    path
}

/// The PostgreSQL server the tests use instead of SQLite, when set: a libpq URL.
pub const POSTGRES_ENV: &str = "SEMAFORE_TEST_POSTGRES";

/// Set by `scripts/pg_test.sh`: a PostgreSQL-only test that finds no server fails instead of
/// skipping, so a misconfigured run cannot pass by testing nothing.
pub const REQUIRE_POSTGRES_ENV: &str = "SEMAFORE_TEST_REQUIRE_POSTGRES";

/// The server URL in `var`, or `None` to skip the test (a failure under
/// [`REQUIRE_POSTGRES_ENV`]).
pub fn postgres_url(var: &str) -> Option<String> {
    match std::env::var(var) {
        Ok(url) if !url.is_empty() => Some(url),
        _ if std::env::var_os(REQUIRE_POSTGRES_ENV).is_some() => {
            panic!("{REQUIRE_POSTGRES_ENV} is set but {var} is not")
        }
        _ => None,
    }
}

/// An empty store: SQLite in memory, or a new PostgreSQL schema when [`POSTGRES_ENV`] is set.
pub fn fresh_store() -> Arc<dyn ActionStore> {
    shared_database("fresh")()
}

/// One empty database that every call of the returned opener connects to again, as separate
/// runtimes (or a restarted one) would: a SQLite file, or a PostgreSQL schema.
pub fn shared_database(name: &str) -> Box<dyn Fn() -> Arc<dyn ActionStore>> {
    match postgres_url(POSTGRES_ENV) {
        Some(url) => postgres_database(&url),
        None if std::env::var("SEMAFORE_TEST_STORE").as_deref() == Ok("memory") => {
            let shared = Arc::new(semafore_actions::MemoryBackend::new());
            Box::new(move || Arc::new(semafore_actions::DocStore::new(shared.clone())))
        }
        None => {
            if name == "fresh" {
                return Box::new(|| Arc::new(SqliteStore::in_memory().unwrap()));
            }
            let path = temp_db(name);
            Box::new(move || Arc::new(SqliteStore::open(&path).unwrap()))
        }
    }
}

#[cfg(feature = "postgres")]
fn postgres_database(url: &str) -> Box<dyn Fn() -> Arc<dyn ActionStore>> {
    use semafore_actions::{PgTls, PostgresStore};
    static N: AtomicU64 = AtomicU64::new(0);
    let schema = format!(
        "d4_{}_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_micros()
    );
    // The synchronous client cannot run on a tokio test thread; create the schema off it.
    let (admin, create) = (url.to_owned(), schema.clone());
    std::thread::spawn(move || {
        let mut c = postgres::Client::connect(&admin, postgres::NoTls).unwrap();
        c.batch_execute(&format!("CREATE SCHEMA {create}")).unwrap();
    })
    .join()
    .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let scoped = format!("{url}{sep}options=-csearch_path%3D{schema}");
    Box::new(move || Arc::new(PostgresStore::connect(&scoped, PgTls::Disable).unwrap()))
}

#[cfg(not(feature = "postgres"))]
fn postgres_database(_url: &str) -> Box<dyn Fn() -> Arc<dyn ActionStore>> {
    panic!("{POSTGRES_ENV} is set but the tests were built without --features postgres");
}
