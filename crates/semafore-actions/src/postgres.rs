//! The [`StoreBackend`] on PostgreSQL, for Semafore-hosted runtimes (feature `postgres`).
//!
//! Session documents and names live in two tables; every call is one statement, and the
//! document compare-and-set is `UPDATE … WHERE version = $n`. The D4 rules themselves run in
//! [`DocStore`], identically on every backend.
//!
//! (Before the document model this store implemented the rules in SQL, with a per-session
//! advisory lock; a first version on `SERIALIZABLE` alone starved `end_session` behind sixty
//! concurrent claims in its own race test.)
//!
//! The synchronous [`postgres`] client runs on a thread the backend owns, so the calls work
//! from any thread, inside a tokio runtime or not. A closed connection is reopened on the
//! next call; a call that cannot reach the database fails closed.

use crate::backend::{Saved, StoreBackend, Stored, Summary};
use crate::docstore::DocStore;
use crate::store::StoreError;
use postgres::{Client, Config, NoTls};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

/// Durable actions in a PostgreSQL database.
pub type PostgresStore = DocStore<PostgresBackend>;

/// Bounds how long connecting may take before the store reports itself unavailable.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Arbitrary constant naming the advisory lock that serializes schema creation.
const MIGRATION_LOCK: i64 = 0x5e3a_f0de_ac71_0b5d;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS semafore_action_docs (
    session_id TEXT PRIMARY KEY,
    version BIGINT NOT NULL,
    doc BYTEA NOT NULL,
    tenant TEXT,
    next_expiry BIGINT,
    unresolved BOOLEAN NOT NULL
);
CREATE INDEX IF NOT EXISTS semafore_action_docs_expiry
    ON semafore_action_docs(next_expiry) WHERE next_expiry IS NOT NULL;
CREATE INDEX IF NOT EXISTS semafore_action_docs_unresolved
    ON semafore_action_docs(tenant) WHERE unresolved;
CREATE TABLE IF NOT EXISTS semafore_action_names (
    name TEXT PRIMARY KEY,
    session_id TEXT NOT NULL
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

/// Session documents in a PostgreSQL database.
pub struct PostgresBackend {
    jobs: mpsc::Sender<Job>,
}

type Job = Box<dyn FnOnce(&mut Link) + Send>;

/// The connection thread's state: the configuration to reconnect with and the live client.
struct Link {
    config: Config,
    tls: Option<tokio_postgres_rustls::MakeRustlsConnect>,
    client: Option<Client>,
}

fn unavailable(e: impl std::fmt::Display) -> StoreError {
    StoreError::Unavailable(e.to_string())
}

fn big(v: u64) -> Result<i64, StoreError> {
    i64::try_from(v).map_err(|_| unavailable(format!("{v} does not fit BIGINT")))
}

impl PostgresBackend {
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

    /// Runs `f` with the live client on the connection thread. A database error fails the
    /// call closed; a closed connection is reopened on the next call.
    fn run<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut Client) -> Result<T, postgres::Error> + Send + 'static,
    ) -> Result<T, StoreError> {
        let (reply, answer) = mpsc::sync_channel(1);
        let job: Job = Box::new(move |link: &mut Link| {
            let _ = reply.send(link.client().and_then(|c| f(c).map_err(unavailable)));
        });
        self.jobs
            .send(job)
            .map_err(|_| unavailable("connection thread stopped"))?;
        answer
            .recv()
            .map_err(|_| unavailable("connection thread stopped"))?
    }
}

impl DocStore<PostgresBackend> {
    /// See [`PostgresBackend::from_url`].
    pub fn from_url(url: &str) -> Result<Self, StoreError> {
        Ok(Self::new(PostgresBackend::from_url(url)?))
    }

    /// See [`PostgresBackend::connect`].
    pub fn connect(url: &str, tls: PgTls) -> Result<Self, StoreError> {
        Ok(Self::new(PostgresBackend::connect(url, tls)?))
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
}

impl StoreBackend for PostgresBackend {
    fn load(&self, session_id: &str) -> Result<Option<Stored>, StoreError> {
        let id = session_id.to_owned();
        let row = self.run(move |c| {
            c.query_opt(
                "SELECT version, doc FROM semafore_action_docs WHERE session_id = $1",
                &[&id],
            )
            .map(|r| r.map(|r| (r.get::<_, i64>(0), r.get::<_, Vec<u8>>(1))))
        })?;
        row.map(|(v, doc)| {
            Ok(Stored {
                version: u64::try_from(v).map_err(|_| unavailable("negative version"))?,
                doc,
            })
        })
        .transpose()
    }

    fn save(
        &self,
        session_id: &str,
        expected: Option<u64>,
        doc: &[u8],
        summary: &Summary,
    ) -> Result<Saved, StoreError> {
        let (id, doc, tenant) = (session_id.to_owned(), doc.to_vec(), summary.tenant.clone());
        let expiry = summary.next_expiry_ms.map(big).transpose()?;
        let unresolved = summary.unresolved;
        let expected = expected.map(big).transpose()?;
        let changed = self.run(move |c| match expected {
            None => c.execute(
                "INSERT INTO semafore_action_docs
                   (session_id, version, doc, tenant, next_expiry, unresolved)
                 VALUES ($1, 1, $2, $3, $4, $5) ON CONFLICT (session_id) DO NOTHING",
                &[&id, &doc, &tenant, &expiry, &unresolved],
            ),
            Some(v) => c.execute(
                "UPDATE semafore_action_docs SET version = $2 + 1, doc = $3, tenant = $4,
                   next_expiry = $5, unresolved = $6 WHERE session_id = $1 AND version = $2",
                &[&id, &v, &doc, &tenant, &expiry, &unresolved],
            ),
        })?;
        Ok(if changed == 1 {
            Saved::Ok
        } else {
            Saved::Conflict
        })
    }

    fn reserve(&self, name: &str, session_id: &str) -> Result<String, StoreError> {
        let (name, id) = (name.to_owned(), session_id.to_owned());
        self.run(move |c| {
            // One statement: either our insert's row, or the existing one.
            let row = c.query_one(
                "WITH ins AS (
                   INSERT INTO semafore_action_names (name, session_id) VALUES ($1, $2)
                   ON CONFLICT (name) DO NOTHING RETURNING session_id)
                 SELECT session_id FROM ins
                 UNION ALL
                 SELECT session_id FROM semafore_action_names WHERE name = $1
                 LIMIT 1",
                &[&name, &id],
            );
            match row {
                Ok(r) => Ok(r.get(0)),
                // A concurrent insert committed between our snapshot and the conflict check:
                // it is visible to a fresh statement.
                Err(_) => c
                    .query_one(
                        "SELECT session_id FROM semafore_action_names WHERE name = $1",
                        &[&name],
                    )
                    .map(|r| r.get(0)),
            }
        })
    }

    fn lookup(&self, name: &str) -> Result<Option<String>, StoreError> {
        let name = name.to_owned();
        self.run(move |c| {
            c.query_opt(
                "SELECT session_id FROM semafore_action_names WHERE name = $1",
                &[&name],
            )
            .map(|r| r.map(|r| r.get(0)))
        })
    }

    fn expiring(&self, now_ms: u64) -> Result<Vec<String>, StoreError> {
        let now = big(now_ms)?;
        self.run(move |c| {
            c.query(
                "SELECT session_id FROM semafore_action_docs WHERE next_expiry < $1
                 ORDER BY session_id",
                &[&now],
            )
            .map(|rows| rows.iter().map(|r| r.get(0)).collect())
        })
    }

    fn unresolved(&self, tenant: &str) -> Result<Vec<String>, StoreError> {
        let tenant = tenant.to_owned();
        self.run(move |c| {
            c.query(
                "SELECT session_id FROM semafore_action_docs WHERE tenant = $1 AND unresolved
                 ORDER BY session_id",
                &[&tenant],
            )
            .map(|rows| rows.iter().map(|r| r.get(0)).collect())
        })
    }
}

fn migrate(client: &mut Client) -> Result<(), StoreError> {
    let mut tx = client.transaction().map_err(unavailable)?;
    // Concurrent CREATE TABLE IF NOT EXISTS can still collide in the catalog; take a lock.
    tx.execute("SELECT pg_advisory_xact_lock($1)", &[&MIGRATION_LOCK])
        .map_err(unavailable)?;
    tx.batch_execute(SCHEMA).map_err(unavailable)?;
    tx.commit().map_err(unavailable)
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
