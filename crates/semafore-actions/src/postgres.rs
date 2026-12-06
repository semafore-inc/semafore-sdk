//! The action store on PostgreSQL, for Semafore-hosted runtimes (feature `postgres`).
//!
//! It keeps the [`SqliteStore`](crate::store::SqliteStore) guarantees with the same calls.
//! SQLite serializes every change on the database file; here every change first takes a
//! transaction-scoped advisory lock on its session, then runs at `READ COMMITTED`, so it sees
//! everything committed before it and changes to one session run one after another, while
//! different sessions proceed in parallel. An action is claimed once, a decision is consumed
//! once, and a session end or intent change lands either before a claim (cancelling it) or
//! after it. `expire`, which spans sessions, locks each affected session in sorted order.
//! A deadlock, serialization failure or unique-key race is retried from the start; any other
//! database error is [`StoreError::Unavailable`] and dispatch fails closed.
//!
//! (A first version relied on `SERIALIZABLE` alone. Its own race test starved `end_session`
//! behind sixty concurrent claims until it ran out of retries.)
//!
//! The synchronous [`postgres`] client runs on a thread the store owns, so the calls work
//! from any thread, inside a tokio runtime or not. A closed connection is reopened on the
//! next call; a call that cannot reach the database fails closed.

mod ops;

use crate::store::StoreError;
use postgres::error::SqlState;
use postgres::{Client, Config, IsolationLevel, NoTls, Transaction};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

/// How many times a transaction is retried after a deadlock, serialization failure or
/// unique-key race.
const MAX_ATTEMPTS: u32 = 16;
/// Bounds how long connecting may take before the store reports itself unavailable.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Arbitrary constant naming the advisory lock that serializes schema creation.
const MIGRATION_LOCK: i64 = 0x5e3a_f0de_ac71_0b5d;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS semafore_actions (
    seq BIGINT GENERATED ALWAYS AS IDENTITY,
    action_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    tenant TEXT NOT NULL,
    proposal TEXT NOT NULL,
    state TEXT NOT NULL,
    reason TEXT,
    result TEXT,
    authorization_json TEXT,
    effect_key TEXT NOT NULL UNIQUE,
    attempts INTEGER NOT NULL DEFAULT 0,
    first_attempt_at BIGINT,
    provider_ref TEXT,
    reconciliation_owner TEXT,
    revoke_requested BOOLEAN NOT NULL DEFAULT FALSE,
    claim_owner TEXT,
    expires_at BIGINT NOT NULL,
    updated_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS semafore_actions_session ON semafore_actions(session_id);
CREATE INDEX IF NOT EXISTS semafore_actions_open ON semafore_actions(tenant, state);
CREATE TABLE IF NOT EXISTS semafore_action_decisions (
    decision_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    consumed_at BIGINT NOT NULL
);
CREATE TABLE IF NOT EXISTS semafore_action_sessions (
    session_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    owner_epoch BIGINT NOT NULL,
    ended_at BIGINT,
    end_reason TEXT
);
CREATE TABLE IF NOT EXISTS semafore_action_intents (
    session_id TEXT NOT NULL,
    key TEXT NOT NULL,
    version BIGINT NOT NULL,
    PRIMARY KEY (session_id, key)
);
";

/// Transport security for the database connection.
#[derive(Clone, Debug)]
pub enum PgTls {
    /// Plain TCP. Only for a database on the same host or a private test network.
    Disable,
    /// TLS required, verified against the system roots plus the PEM certificates in
    /// `extra_roots` (for example the Amazon RDS CA bundle).
    Verify { extra_roots: Option<PathBuf> },
}

/// Actions in a PostgreSQL database.
pub struct PostgresStore {
    jobs: mpsc::Sender<Job>,
}

type Job = Box<dyn FnOnce(&mut Link) + Send>;

/// The connection thread's state: the configuration to reconnect with and the live client.
struct Link {
    config: Config,
    tls: Option<tokio_postgres_rustls::MakeRustlsConnect>,
    client: Option<Client>,
}

/// An error inside a transaction: a refusal or bad data from the store's own logic, or a
/// database error that may be worth retrying.
enum Fail {
    Store(StoreError),
    Db(postgres::Error),
}

impl From<StoreError> for Fail {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

impl From<postgres::Error> for Fail {
    fn from(e: postgres::Error) -> Self {
        Self::Db(e)
    }
}

fn unavailable(e: impl std::fmt::Display) -> StoreError {
    StoreError::Unavailable(e.to_string())
}

fn retryable(e: &postgres::Error) -> bool {
    matches!(
        e.code(),
        Some(c) if *c == SqlState::T_R_SERIALIZATION_FAILURE
            || *c == SqlState::T_R_DEADLOCK_DETECTED
            || *c == SqlState::UNIQUE_VIOLATION
    )
}

impl PostgresStore {
    /// Connects with the transport security the URL asks for, as libpq names it: TLS is
    /// required and verified unless `sslmode=disable` (`prefer` and `allow` are tightened to
    /// verified TLS, never downgraded); `sslrootcert=<path>` adds a PEM CA bundle such as the
    /// Amazon RDS one. Only the `postgres://` URL form carries `sslrootcert`.
    pub fn from_url(url: &str) -> Result<Self, StoreError> {
        let (url, tls) = tls_from_url(url);
        Self::connect(&url, tls)
    }

    /// Connects to the database at `url` (a libpq URL or key/value string), creates the
    /// tables if they are missing and returns the store. Fails if the database cannot be
    /// reached or the schema cannot be created.
    pub fn connect(url: &str, tls: PgTls) -> Result<Self, StoreError> {
        let mut config = Config::from_str(url).map_err(unavailable)?;
        if config.get_connect_timeout().is_none() {
            config.connect_timeout(CONNECT_TIMEOUT);
        }
        let tls = match tls {
            PgTls::Disable => {
                config.ssl_mode(postgres::config::SslMode::Disable);
                None
            }
            PgTls::Verify { extra_roots } => {
                config.ssl_mode(postgres::config::SslMode::Require);
                Some(rustls_connector(extra_roots.as_deref())?)
            }
        };
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("semafore-actions-pg".into())
            .spawn(move || {
                let mut link = Link {
                    config,
                    tls,
                    client: None,
                };
                let ready = link.client().and_then(migrate);
                let failed = ready.is_err();
                let _ = ready_tx.send(ready);
                if failed {
                    return;
                }
                // Ends when the store, and with it the sender, is dropped.
                for job in inbox {
                    job(&mut link);
                }
            })
            .map_err(unavailable)?;
        ready_rx
            .recv()
            .map_err(|_| unavailable("connection thread stopped"))??;
        Ok(Self { jobs })
    }

    /// Runs `f` in one transaction on the connection thread, retrying it from the start after
    /// a deadlock, serialization failure or unique-key race. `f` takes its session lock
    /// first. Refusals commit (an expired claim cancels the action); errors roll back.
    fn write<T: Send + 'static>(
        &self,
        f: impl Fn(&mut Transaction<'_>) -> Result<T, Fail> + Send + 'static,
    ) -> Result<T, StoreError> {
        let (reply, answer) = mpsc::sync_channel(1);
        let job: Job = Box::new(move |link: &mut Link| {
            let _ = reply.send(link.transact(&f));
        });
        self.jobs
            .send(job)
            .map_err(|_| unavailable("connection thread stopped"))?;
        answer
            .recv()
            .map_err(|_| unavailable("connection thread stopped"))?
    }
}

impl Link {
    /// The live client, reconnecting if the last one closed.
    fn client(&mut self) -> Result<&mut Client, StoreError> {
        if self.client.as_ref().is_none_or(Client::is_closed) {
            self.client = None;
            let client = match &self.tls {
                None => self.config.connect(NoTls),
                Some(tls) => self.config.connect(tls.clone()),
            }
            .map_err(unavailable)?;
            self.client = Some(client);
        }
        Ok(self.client.as_mut().expect("connected above"))
    }

    fn transact<T>(
        &mut self,
        f: &impl Fn(&mut Transaction<'_>) -> Result<T, Fail>,
    ) -> Result<T, StoreError> {
        let mut last = None;
        for _ in 0..MAX_ATTEMPTS {
            let client = self.client()?;
            let mut tx = client
                .build_transaction()
                .isolation_level(IsolationLevel::ReadCommitted)
                .start()
                .map_err(unavailable)?;
            let out = f(&mut tx);
            let failure = match out {
                Err(Fail::Db(e)) => e,
                Err(Fail::Store(e @ StoreError::Unavailable(_))) => return Err(e),
                Ok(v) => match tx.commit() {
                    Ok(()) => return Ok(v),
                    Err(e) => e,
                },
                Err(Fail::Store(refusal)) => match tx.commit() {
                    Ok(()) => return Err(refusal),
                    Err(e) => e,
                },
            };
            if !retryable(&failure) {
                return Err(unavailable(failure));
            }
            last = Some(failure);
        }
        Err(unavailable(format!(
            "gave up after {MAX_ATTEMPTS} attempts: {}",
            last.map(|e| e.to_string()).unwrap_or_default()
        )))
    }
}

/// Splits `sslrootcert` out of a URL's query (the client library does not know it) and
/// chooses the transport security from `sslmode`.
fn tls_from_url(url: &str) -> (String, PgTls) {
    let Some((base, query)) = url.split_once('?') else {
        return (url.to_owned(), PgTls::Verify { extra_roots: None });
    };
    let mut kept = Vec::new();
    let (mut disable, mut root) = (false, None);
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        match pair.split_once('=') {
            Some(("sslrootcert", path)) => root = Some(PathBuf::from(path)),
            // Set by `connect` from the choice made here; the client library would reject
            // libpq's `verify-ca` and `verify-full`.
            Some(("sslmode", mode)) => disable = mode == "disable",
            _ => kept.push(pair),
        }
    }
    let url = if kept.is_empty() {
        base.to_owned()
    } else {
        format!("{base}?{}", kept.join("&"))
    };
    let tls = if disable {
        PgTls::Disable
    } else {
        PgTls::Verify { extra_roots: root }
    };
    (url, tls)
}

fn migrate(client: &mut Client) -> Result<(), StoreError> {
    let mut tx = client.transaction().map_err(unavailable)?;
    // Concurrent CREATE TABLE IF NOT EXISTS can still collide in the catalog; take a lock.
    tx.execute("SELECT pg_advisory_xact_lock($1)", &[&MIGRATION_LOCK])
        .map_err(unavailable)?;
    tx.batch_execute(SCHEMA).map_err(unavailable)?;
    tx.commit().map_err(unavailable)
}

fn rustls_connector(
    extra_roots: Option<&std::path::Path>,
) -> Result<tokio_postgres_rustls::MakeRustlsConnect, StoreError> {
    let mut roots = rustls::RootCertStore::empty();
    let native = rustls_native_certs::load_native_certs();
    for cert in native.certs {
        // A system root rustls cannot parse is skipped, as browsers do.
        let _ = roots.add(cert);
    }
    if let Some(path) = extra_roots {
        use rustls::pki_types::CertificateDer;
        use rustls::pki_types::pem::PemObject;
        for cert in CertificateDer::pem_file_iter(path).map_err(unavailable)? {
            roots.add(cert.map_err(unavailable)?).map_err(unavailable)?;
        }
    }
    if roots.is_empty() {
        return Err(unavailable("no trusted root certificates for the database"));
    }
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(unavailable)?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(tokio_postgres_rustls::MakeRustlsConnect::new(config))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roots(tls: &PgTls) -> Option<Option<PathBuf>> {
        match tls {
            PgTls::Disable => None,
            PgTls::Verify { extra_roots } => Some(extra_roots.clone()),
        }
    }

    #[test]
    fn tls_is_verified_unless_disabled() {
        let (url, tls) = tls_from_url("postgres://u@db:5432/x");
        assert_eq!(url, "postgres://u@db:5432/x");
        assert_eq!(roots(&tls), Some(None));
        let (_, tls) = tls_from_url("postgres://u@db/x?sslmode=prefer");
        assert_eq!(roots(&tls), Some(None), "prefer is never a downgrade");
        let (url, tls) = tls_from_url("postgres://u@db/x?sslmode=disable&application_name=a");
        assert_eq!(url, "postgres://u@db/x?application_name=a");
        assert!(roots(&tls).is_none());
    }

    #[test]
    fn sslrootcert_is_taken_out_of_the_url() {
        let (url, tls) =
            tls_from_url("postgres://u@db/x?sslrootcert=/etc/rds/ca.pem&sslmode=verify-full");
        assert_eq!(url, "postgres://u@db/x");
        assert_eq!(roots(&tls), Some(Some(PathBuf::from("/etc/rds/ca.pem"))));
        let (url, _) = tls_from_url("postgres://u@db/x?sslrootcert=/ca.pem");
        assert_eq!(url, "postgres://u@db/x");
    }
}
