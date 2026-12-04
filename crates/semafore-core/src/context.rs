//! Versioned context store.
//!
//! Each key has its own version, so a new visual sample only invalidates work that read the
//! changed key (Plan 29 D3). The store's commit sequence is the wire `context_version`.

use semafore_protocol::DepRef;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Context key, such as `obs.camera`, `user.intent` or `scene.identified`.
pub type Key = String;

/// Per-key version. Zero means the key has never been written.
pub type Version = u64;

/// A key and the version that was read.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Dep {
    pub key: Key,
    pub version: Version,
}

impl From<&Dep> for DepRef {
    fn from(d: &Dep) -> Self {
        DepRef {
            key: d.key.clone(),
            version: d.version,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub value: serde_json::Value,
    pub version: Version,
    /// Store commit sequence at which this version was written.
    pub seq: u64,
}

/// A dependency whose key changed after it was read.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("stale dependency {key}: read version {read}, current version {current}")]
pub struct Stale {
    pub key: Key,
    pub read: Version,
    pub current: Version,
}

#[derive(Clone, Debug, Default)]
pub struct ContextStore {
    entries: BTreeMap<Key, Entry>,
    seq: u64,
}

impl ContextStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Monotonic commit sequence; the wire `context_version`.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn get(&self, key: &str) -> Option<&Entry> {
        self.entries.get(key)
    }

    pub fn version_of(&self, key: &str) -> Version {
        self.entries.get(key).map_or(0, |e| e.version)
    }

    /// Records the current version of each key, for a task to carry as its dependencies.
    pub fn read<I, K>(&self, keys: I) -> Vec<Dep>
    where
        I: IntoIterator<Item = K>,
        K: Into<Key>,
    {
        keys.into_iter()
            .map(|k| {
                let key = k.into();
                let version = self.version_of(&key);
                Dep { key, version }
            })
            .collect()
    }

    /// Returns the first dependency that changed since it was read.
    pub fn validate(&self, deps: &[Dep]) -> Result<(), Stale> {
        for d in deps {
            let current = self.version_of(&d.key);
            if current != d.version {
                return Err(Stale {
                    key: d.key.clone(),
                    read: d.version,
                    current,
                });
            }
        }
        Ok(())
    }

    /// Writes unconditionally (perception commits) and returns the key's new version.
    pub fn commit(&mut self, key: impl Into<Key>, value: serde_json::Value) -> Version {
        let key = key.into();
        self.seq += 1;
        let version = self.version_of(&key) + 1;
        self.entries.insert(
            key,
            Entry {
                value,
                version,
                seq: self.seq,
            },
        );
        version
    }

    /// Writes only if every dependency is still current. This is the context-commit fence.
    pub fn commit_if_current(
        &mut self,
        key: impl Into<Key>,
        value: serde_json::Value,
        deps: &[Dep],
    ) -> Result<Version, Stale> {
        self.validate(deps)?;
        Ok(self.commit(key, value))
    }

    /// Read-only view of every entry, for prompts and snapshots.
    pub fn entries(&self) -> impl Iterator<Item = (&Key, &Entry)> {
        self.entries.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn versions_are_per_key_and_seq_is_global() {
        let mut s = ContextStore::new();
        assert_eq!(s.commit("a", json!(1)), 1);
        assert_eq!(s.commit("b", json!(1)), 1);
        assert_eq!(s.commit("a", json!(2)), 2);
        assert_eq!(s.seq(), 3);
        assert_eq!(s.version_of("missing"), 0);
    }

    #[test]
    fn commit_if_current_fences_stale_reads() {
        let mut s = ContextStore::new();
        s.commit("scene", json!("cup"));
        let deps = s.read(["scene", "intent"]);
        s.commit("scene", json!("bowl"));
        let err = s
            .commit_if_current("answer", json!("a cup"), &deps)
            .unwrap_err();
        assert_eq!(
            err,
            Stale {
                key: "scene".into(),
                read: 1,
                current: 2
            }
        );
        assert!(s.get("answer").is_none());

        let fresh = s.read(["scene"]);
        assert_eq!(
            s.commit_if_current("answer", json!("a bowl"), &fresh),
            Ok(1)
        );
    }

    #[test]
    fn unrelated_change_does_not_invalidate() {
        let mut s = ContextStore::new();
        s.commit("scene", json!("cup"));
        let deps = s.read(["scene"]);
        s.commit("audio.level", json!(0.4));
        assert!(s.validate(&deps).is_ok());
    }
}
