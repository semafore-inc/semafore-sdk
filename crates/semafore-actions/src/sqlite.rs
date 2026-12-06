//! The [`StoreBackend`] on SQLite: one runtime, or several sharing one database file.

use crate::backend::{Saved, StoreBackend, Stored, Summary};
use crate::docstore::DocStore;
use crate::store::StoreError;
use rusqlite::{Connection, OptionalExtension, params};
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

/// Durable actions in a SQLite database file (or in memory, for tests).
pub type SqliteStore = DocStore<SqliteBackend>;

const SCHEMA: &str = "
PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
CREATE TABLE IF NOT EXISTS semafore_docs (
    session_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    doc BLOB NOT NULL,
    tenant TEXT,
    next_expiry INTEGER,
    unresolved INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS semafore_docs_expiry ON semafore_docs(next_expiry);
CREATE INDEX IF NOT EXISTS semafore_docs_unresolved ON semafore_docs(tenant, unresolved);
CREATE TABLE IF NOT EXISTS semafore_names (
    name TEXT PRIMARY KEY,
    session_id TEXT NOT NULL
);
";

pub struct SqliteBackend {
    conn: Mutex<Connection>,
}

impl From<rusqlite::Error> for StoreError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Unavailable(e.to_string())
    }
}

fn big(v: u64) -> Result<i64, StoreError> {
    i64::try_from(v).map_err(|_| StoreError::Unavailable(format!("{v} does not fit SQLite")))
}

impl SqliteBackend {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::init(Connection::open(path)?)
    }

    pub fn in_memory() -> Result<Self, StoreError> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self, StoreError> {
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.execute_batch(SCHEMA)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>, StoreError> {
        self.conn
            .lock()
            .map_err(|_| StoreError::Unavailable("store lock poisoned".into()))
    }

    fn sessions(&self, sql: &str, arg: &dyn rusqlite::ToSql) -> Result<Vec<String>, StoreError> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt.query_map([arg], |r| r.get(0))?;
        Ok(rows.collect::<Result<_, _>>()?)
    }
}

impl DocStore<SqliteBackend> {
    /// Opens or creates the database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        Ok(Self::new(SqliteBackend::open(path)?))
    }

    /// A private in-memory database.
    pub fn in_memory() -> Result<Self, StoreError> {
        Ok(Self::new(SqliteBackend::in_memory()?))
    }
}

impl StoreBackend for SqliteBackend {
    fn load(&self, session_id: &str) -> Result<Option<Stored>, StoreError> {
        let conn = self.conn()?;
        let row = conn
            .query_row(
                "SELECT version, doc FROM semafore_docs WHERE session_id = ?1",
                [session_id],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?)),
            )
            .optional()?;
        row.map(|(v, doc)| {
            Ok(Stored {
                version: u64::try_from(v)
                    .map_err(|_| StoreError::Unavailable("bad version".into()))?,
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
        let conn = self.conn()?;
        let expiry = summary.next_expiry_ms.map(big).transpose()?;
        let changed = match expected {
            None => conn.execute(
                "INSERT INTO semafore_docs (session_id, version, doc, tenant, next_expiry, unresolved)
                 VALUES (?1, 1, ?2, ?3, ?4, ?5) ON CONFLICT(session_id) DO NOTHING",
                params![session_id, doc, summary.tenant, expiry, summary.unresolved],
            )?,
            Some(v) => conn.execute(
                "UPDATE semafore_docs SET version = ?2 + 1, doc = ?3, tenant = ?4,
                   next_expiry = ?5, unresolved = ?6 WHERE session_id = ?1 AND version = ?2",
                params![session_id, big(v)?, doc, summary.tenant, expiry, summary.unresolved],
            )?,
        };
        Ok(if changed == 1 {
            Saved::Ok
        } else {
            Saved::Conflict
        })
    }

    fn reserve(&self, name: &str, session_id: &str) -> Result<String, StoreError> {
        let conn = self.conn()?;
        conn.execute(
            "INSERT INTO semafore_names (name, session_id) VALUES (?1, ?2)
             ON CONFLICT(name) DO NOTHING",
            params![name, session_id],
        )?;
        Ok(conn.query_row(
            "SELECT session_id FROM semafore_names WHERE name = ?1",
            [name],
            |r| r.get(0),
        )?)
    }

    fn lookup(&self, name: &str) -> Result<Option<String>, StoreError> {
        Ok(self
            .conn()?
            .query_row(
                "SELECT session_id FROM semafore_names WHERE name = ?1",
                [name],
                |r| r.get(0),
            )
            .optional()?)
    }

    fn expiring(&self, now_ms: u64) -> Result<Vec<String>, StoreError> {
        self.sessions(
            "SELECT session_id FROM semafore_docs WHERE next_expiry < ?1 ORDER BY session_id",
            &big(now_ms)?,
        )
    }

    fn unresolved(&self, tenant: &str) -> Result<Vec<String>, StoreError> {
        self.sessions(
            "SELECT session_id FROM semafore_docs WHERE tenant = ?1 AND unresolved = 1
             ORDER BY session_id",
            &tenant,
        )
    }
}
