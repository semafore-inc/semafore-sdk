//! PostgreSQL-only behaviour of the action store: connection loss, unreachable databases and
//! heavier cross-runtime races. The D4 matrix and property test also run against PostgreSQL
//! when `SEMAFORE_TEST_POSTGRES` is set (`make sdk-pg-test`).
#![cfg(feature = "postgres")]

mod support;

use semafore_actions::{ActionState, ActionStore, PgTls, PostgresStore};
use std::sync::Arc;
use std::time::{Duration, Instant};
use support::*;

/// A new schema on the test server and a URL whose connections use it under `app_name`.
fn database(app_name: &str) -> Option<(String, String)> {
    let url = postgres_url(POSTGRES_ENV)?;
    let schema = format!("t_{app_name}_{}", std::process::id());
    let admin = url.clone();
    let create = schema.clone();
    std::thread::spawn(move || {
        let mut c = postgres::Client::connect(&admin, postgres::NoTls).unwrap();
        c.batch_execute(&format!(
            "DROP SCHEMA IF EXISTS {create} CASCADE; CREATE SCHEMA {create}"
        ))
        .unwrap();
    })
    .join()
    .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let scoped = format!("{url}{sep}options=-csearch_path%3D{schema}&application_name={app_name}");
    Some((url, scoped))
}

fn open(url: &str) -> Arc<dyn ActionStore> {
    Arc::new(PostgresStore::connect(url, PgTls::Disable).unwrap())
}

#[test]
fn unreachable_database_fails_closed() {
    let started = Instant::now();
    let err = PostgresStore::connect(
        "postgres://nobody@127.0.0.1:1/none?connect_timeout=2",
        PgTls::Disable,
    )
    .err()
    .expect("nothing listens on port 1");
    assert_eq!(err.code(), "store_unavailable");
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn tls_without_a_readable_root_file_is_refused() {
    let err = PostgresStore::connect(
        "postgres://nobody@127.0.0.1:1/none",
        PgTls::Verify {
            extra_roots: Some("/nonexistent/rds-ca.pem".into()),
        },
    )
    .err()
    .expect("missing root file");
    assert_eq!(err.code(), "store_unavailable");
}

#[test]
fn four_runtimes_claim_each_action_once() {
    let Some((_, url)) = database("race4") else {
        return;
    };
    let stores: Vec<_> = (0..4).map(|_| open(&url)).collect();
    stores[0].take_ownership(SESSION, OWNER, 0).unwrap();
    for n in 0..100 {
        stores[0]
            .insert(&proposal(n, &args(), &[], 0), &permit(), 0)
            .unwrap();
    }
    let threads: Vec<_> = stores
        .iter()
        .cloned()
        .map(|s| {
            std::thread::spawn(move || {
                (0..100)
                    .filter(|n| s.claim(&format!("act_{n}"), OWNER, 1).is_ok())
                    .count()
            })
        })
        .collect();
    let won: usize = threads.into_iter().map(|t| t.join().unwrap()).sum();
    assert_eq!(
        won, 100,
        "every action claimed exactly once across four runtimes"
    );
}

#[test]
fn session_end_and_claims_never_both_win() {
    let Some((_, url)) = database("endrace") else {
        return;
    };
    let (a, b) = (open(&url), open(&url));
    a.take_ownership(SESSION, OWNER, 0).unwrap();
    for n in 0..60 {
        a.insert(&proposal(n, &args(), &[], 0), &permit(), 0)
            .unwrap();
    }
    let claimer = std::thread::spawn(move || {
        (0..60)
            .filter(|n| a.claim(&format!("act_{n}"), OWNER, 1).is_ok())
            .count()
    });
    std::thread::sleep(Duration::from_millis(5));
    let cancelled = b.end_session(SESSION, "session_ended", 2).unwrap().len();
    let claimed = claimer.join().unwrap();
    assert_eq!(
        claimed + cancelled,
        60,
        "each action claimed or cancelled, never both"
    );
    for r in b.session_actions(SESSION).unwrap() {
        assert!(matches!(
            r.state,
            ActionState::Executing | ActionState::Cancelled
        ));
    }
}

#[test]
fn lost_connection_fails_closed_then_recovers() {
    let Some((admin, url)) = database("lostconn") else {
        return;
    };
    let s = open(&url);
    s.take_ownership(SESSION, OWNER, 0).unwrap();
    s.insert(&proposal(1, &args(), &[], 0), &permit(), 0)
        .unwrap();
    std::thread::spawn(move || {
        let mut c = postgres::Client::connect(&admin, postgres::NoTls).unwrap();
        let killed: i64 = c
            .query_one(
                "SELECT count(pg_terminate_backend(pid)) FROM pg_stat_activity
                 WHERE application_name = 'lostconn'",
                &[],
            )
            .unwrap()
            .get(0);
        assert_eq!(killed, 1);
    })
    .join()
    .unwrap();
    // The first call may notice the dead connection: it must fail closed, never claim.
    match s.claim("act_1", OWNER, 1) {
        Ok(c) => assert_eq!(c.record.state, ActionState::Executing),
        Err(e) => {
            assert_eq!(e.code(), "store_unavailable");
            // Reconnects and the action was not claimed by the failed call.
            let c = s.claim("act_1", OWNER, 1).unwrap();
            assert_eq!(c.record.state, ActionState::Executing);
        }
    }
    assert_eq!(
        s.claim("act_1", OWNER, 2).unwrap_err().code(),
        "already_claimed"
    );
}

/// A TLS URL for the test server whose `sslrootcert` is the container's throwaway CA.
fn tls_url(app_name: &str) -> Option<String> {
    let url = postgres_url("SEMAFORE_TEST_POSTGRES_TLS")?;
    let (_, scoped) = database(app_name)?;
    let schema_options = scoped.split_once('?').map(|(_, q)| q).unwrap_or_default();
    Some(format!("{url}&{schema_options}"))
}

#[test]
fn verified_tls_with_the_database_ca() {
    let Some(url) = tls_url("tlsok") else {
        return;
    };
    let s = PostgresStore::from_url(&url).expect("TLS verified against the test CA");
    s.take_ownership(SESSION, OWNER, 0).unwrap();
    s.insert(&proposal(1, &args(), &[], 0), &permit(), 0)
        .unwrap();
    assert_eq!(
        s.get("act_1").unwrap().unwrap().state,
        ActionState::Authorized
    );
    let admin = std::env::var(POSTGRES_ENV).unwrap();
    let ssl: bool = std::thread::spawn(move || {
        let mut c = postgres::Client::connect(&admin, postgres::NoTls).unwrap();
        c.query_one(
            "SELECT bool_and(s.ssl) FROM pg_stat_ssl s JOIN pg_stat_activity a USING (pid)
             WHERE a.application_name = 'tlsok'",
            &[],
        )
        .unwrap()
        .get(0)
    })
    .join()
    .unwrap();
    assert!(ssl, "the store's connection is encrypted");
}

#[test]
fn a_server_outside_the_trusted_roots_is_refused() {
    let Some(url) = tls_url("tlsbad") else {
        return;
    };
    // Same server, without its CA: only the system roots remain, which do not sign it.
    let untrusted: String = url
        .split(['?', '&'])
        .enumerate()
        .filter(|(_, p)| !p.starts_with("sslrootcert="))
        .map(|(i, p)| match i {
            0 => p.to_owned(),
            1 => format!("?{p}"),
            _ => format!("&{p}"),
        })
        .collect();
    assert!(!untrusted.contains("sslrootcert"));
    let err = PostgresStore::from_url(&untrusted)
        .err()
        .expect("certificate not trusted");
    assert_eq!(err.code(), "store_unavailable");
    // `sslmode=prefer` does not downgrade to plain TCP either.
    let err = PostgresStore::from_url(&format!("{untrusted}&sslmode=prefer"))
        .err()
        .expect("prefer is tightened to verified TLS");
    assert_eq!(err.code(), "store_unavailable");
}
