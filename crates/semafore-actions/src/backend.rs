//! The storage a durable action store needs, and nothing more.
//!
//! Every D4 rule (claims, fences, owner epochs, decisions, expiry) is implemented once, in
//! [`DocStore`](crate::DocStore), over one document per session. A database adapter only
//! stores those documents and a few names. The one hard requirement is an atomic
//! compare-and-set on a document's version, which every common database offers natively:
//! `UPDATE … WHERE version = ?` in SQL, a condition expression in DynamoDB, a versioned
//! `findOneAndUpdate` in MongoDB, a transaction in Firestore, `WATCH`/`MULTI` in Redis.
//! [`conformance`](crate::conformance) checks an adapter before anyone relies on it.

use crate::store::StoreError;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// A session document as stored, with its version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stored {
    pub version: u64,
    pub doc: Vec<u8>,
}

/// What the store needs to find a document without reading it, written with it atomically.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    /// Set once the session has an action.
    pub tenant: Option<String>,
    /// The earliest expiry among actions not yet claimed, for `expire`.
    pub next_expiry_ms: Option<u64>,
    /// Whether some action is `executing` or `unknown`, for `unresolved`.
    pub unresolved: bool,
}

/// The result of a compare-and-set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Saved {
    Ok,
    /// The document changed (or appeared) since it was read; nothing was written.
    Conflict,
}

/// Document storage for [`DocStore`](crate::DocStore). Every call is atomic on its own; no
/// call spans two documents. Errors are [`StoreError::Unavailable`] and fail dispatch closed.
pub trait StoreBackend: Send + Sync {
    /// The session's document, or `None` if it was never written.
    fn load(&self, session_id: &str) -> Result<Option<Stored>, StoreError>;

    /// Writes `doc` and `summary` if the stored version is still `expected` (`None`: only if
    /// no document exists). The new version is `expected + 1`, or 1 for a new document.
    fn save(
        &self,
        session_id: &str,
        expected: Option<u64>,
        doc: &[u8],
        summary: &Summary,
    ) -> Result<Saved, StoreError>;

    /// Binds `name` to `session_id` unless it is already bound, and returns the session it is
    /// bound to now (`session_id` itself when this call or an earlier one bound it).
    fn reserve(&self, name: &str, session_id: &str) -> Result<String, StoreError>;

    /// The session `name` is bound to.
    fn lookup(&self, name: &str) -> Result<Option<String>, StoreError>;

    /// Sessions whose summary has `next_expiry_ms < now_ms`.
    fn expiring(&self, now_ms: u64) -> Result<Vec<String>, StoreError>;

    /// Sessions of `tenant` whose summary has `unresolved` set.
    fn unresolved(&self, tenant: &str) -> Result<Vec<String>, StoreError>;
}

impl<B: StoreBackend + ?Sized> StoreBackend for Arc<B> {
    fn load(&self, session_id: &str) -> Result<Option<Stored>, StoreError> {
        (**self).load(session_id)
    }
    fn save(
        &self,
        session_id: &str,
        expected: Option<u64>,
        doc: &[u8],
        summary: &Summary,
    ) -> Result<Saved, StoreError> {
        (**self).save(session_id, expected, doc, summary)
    }
    fn reserve(&self, name: &str, session_id: &str) -> Result<String, StoreError> {
        (**self).reserve(name, session_id)
    }
    fn lookup(&self, name: &str) -> Result<Option<String>, StoreError> {
        (**self).lookup(name)
    }
    fn expiring(&self, now_ms: u64) -> Result<Vec<String>, StoreError> {
        (**self).expiring(now_ms)
    }
    fn unresolved(&self, tenant: &str) -> Result<Vec<String>, StoreError> {
        (**self).unresolved(tenant)
    }
}

/// Documents in process memory: for tests, and the reference the adapters are checked against.
#[derive(Default)]
pub struct MemoryBackend {
    inner: Mutex<Memory>,
}

#[derive(Default)]
struct Memory {
    docs: HashMap<String, (Stored, Summary)>,
    names: HashMap<String, String>,
}

impl MemoryBackend {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Memory>, StoreError> {
        self.inner
            .lock()
            .map_err(|_| StoreError::Unavailable("memory backend lock poisoned".into()))
    }
}

impl StoreBackend for MemoryBackend {
    fn load(&self, session_id: &str) -> Result<Option<Stored>, StoreError> {
        Ok(self.lock()?.docs.get(session_id).map(|(s, _)| s.clone()))
    }

    fn save(
        &self,
        session_id: &str,
        expected: Option<u64>,
        doc: &[u8],
        summary: &Summary,
    ) -> Result<Saved, StoreError> {
        let mut m = self.lock()?;
        let current = m.docs.get(session_id).map(|(s, _)| s.version);
        if current != expected {
            return Ok(Saved::Conflict);
        }
        let stored = Stored {
            version: expected.map_or(1, |v| v + 1),
            doc: doc.to_vec(),
        };
        m.docs
            .insert(session_id.to_owned(), (stored, summary.clone()));
        Ok(Saved::Ok)
    }

    fn reserve(&self, name: &str, session_id: &str) -> Result<String, StoreError> {
        Ok(self
            .lock()?
            .names
            .entry(name.to_owned())
            .or_insert_with(|| session_id.to_owned())
            .clone())
    }

    fn lookup(&self, name: &str) -> Result<Option<String>, StoreError> {
        Ok(self.lock()?.names.get(name).cloned())
    }

    fn expiring(&self, now_ms: u64) -> Result<Vec<String>, StoreError> {
        let mut out: Vec<_> = self
            .lock()?
            .docs
            .iter()
            .filter(|(_, (_, s))| s.next_expiry_ms.is_some_and(|e| e < now_ms))
            .map(|(k, _)| k.clone())
            .collect();
        out.sort();
        Ok(out)
    }

    fn unresolved(&self, tenant: &str) -> Result<Vec<String>, StoreError> {
        let mut out: Vec<_> = self
            .lock()?
            .docs
            .iter()
            .filter(|(_, (_, s))| s.unresolved && s.tenant.as_deref() == Some(tenant))
            .map(|(k, _)| k.clone())
            .collect();
        out.sort();
        Ok(out)
    }
}
