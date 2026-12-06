//! The backend test kit against every backend this crate ships, and proof that it catches
//! broken ones.

mod support;

use semafore_actions::conformance::check_backend;
use semafore_actions::store::SqliteStore;
use semafore_actions::{MemoryBackend, Saved, StoreBackend, StoreError, Stored, Summary};
use std::sync::Arc;

fn assert_passes(name: &str, report: semafore_actions::conformance::Report) {
    assert!(
        report.passed(),
        "{name} failed the kit: {:#?}",
        report.failures()
    );
    assert_eq!(report.checks.len(), 14);
}

#[test]
fn memory_backend_passes() {
    let shared: Arc<dyn StoreBackend> = Arc::new(MemoryBackend::new());
    assert_passes("memory", check_backend(&move || shared.clone()));
}

#[test]
fn sqlite_backend_passes_with_separate_connections() {
    let path = support::temp_db("kit");
    let open = move || -> Arc<dyn StoreBackend> {
        Arc::new(semafore_actions::sqlite::SqliteBackend::open(&path).unwrap())
    };
    assert_passes("sqlite", check_backend(&open));
    // The store type the runtime uses is the same engine over that backend.
    let _: &SqliteStore = &SqliteStore::in_memory().unwrap();
}

#[cfg(feature = "postgres")]
#[test]
fn postgres_backend_passes_with_separate_connections() {
    let Some(url) = support::postgres_url(support::POSTGRES_ENV) else {
        return;
    };
    let open = move || -> Arc<dyn StoreBackend> {
        Arc::new(
            semafore_actions::postgres::PostgresBackend::connect(
                &url,
                semafore_actions::PgTls::Disable,
            )
            .unwrap(),
        )
    };
    assert_passes("postgres", check_backend(&open));
}

/// Wraps the memory backend and breaks one guarantee.
struct Broken {
    inner: Arc<MemoryBackend>,
    fault: Fault,
}

#[derive(Clone, Copy)]
enum Fault {
    /// Writes whatever version it was given: a last-writer-wins store.
    IgnoreVersion,
    /// Rebinds names to the latest caller.
    ReserveOverwrites,
}

impl StoreBackend for Broken {
    fn load(&self, s: &str) -> Result<Option<Stored>, StoreError> {
        self.inner.load(s)
    }
    fn save(
        &self,
        s: &str,
        expected: Option<u64>,
        doc: &[u8],
        sum: &Summary,
    ) -> Result<Saved, StoreError> {
        if let Fault::IgnoreVersion = self.fault {
            let current = self.inner.load(s)?.map(|d| d.version);
            return self.inner.save(s, current, doc, sum);
        }
        self.inner.save(s, expected, doc, sum)
    }
    fn reserve(&self, name: &str, s: &str) -> Result<String, StoreError> {
        if let Fault::ReserveOverwrites = self.fault {
            // Emulate a plain upsert: the caller always wins.
            let _ = self.inner.reserve(name, s)?;
            return Ok(s.to_owned());
        }
        self.inner.reserve(name, s)
    }
    fn lookup(&self, name: &str) -> Result<Option<String>, StoreError> {
        self.inner.lookup(name)
    }
    fn expiring(&self, now: u64) -> Result<Vec<String>, StoreError> {
        self.inner.expiring(now)
    }
    fn unresolved(&self, t: &str) -> Result<Vec<String>, StoreError> {
        self.inner.unresolved(t)
    }
}

fn failing_checks(fault: Fault) -> Vec<String> {
    let inner = Arc::new(MemoryBackend::new());
    let report = check_backend(&move || -> Arc<dyn StoreBackend> {
        Arc::new(Broken {
            inner: inner.clone(),
            fault,
        })
    });
    report
        .checks
        .into_iter()
        .filter(|c| c.failure.is_some())
        .map(|c| c.name.to_owned())
        .collect()
}

#[test]
fn a_last_writer_wins_store_is_caught() {
    let failed = failing_checks(Fault::IgnoreVersion);
    for must in [
        "create_only_once",
        "update_needs_current_version",
        "no_lost_updates_across_handles",
    ] {
        assert!(
            failed.iter().any(|f| f == must),
            "{must} not caught; failed: {failed:?}"
        );
    }
}

#[test]
fn a_store_without_put_if_absent_is_caught() {
    let failed = failing_checks(Fault::ReserveOverwrites);
    assert!(
        failed.iter().any(|f| f == "reserve_binds_first_session"),
        "failed: {failed:?}"
    );
}
