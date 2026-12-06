//! Durable actions (Plan 29 D4) for Python agents: the store configuration, the JSON shapes
//! exchanged with `Agent._execute_action` / `_readback_action`, and the backend helpers that
//! sign decisions.

use crate::store_backend::PyBackend;
use crate::{runtime_err, value_err};
use pyo3::prelude::*;
use semafore_actions::decision::{self, Decision, DecisionVerifier};
use semafore_actions::store::SqliteStore;
use semafore_actions::{
    ActionStore, EffectError, EffectOutcome, Idempotency, Policy, Readback, Scope,
};
use semafore_actions::{DocStore, PostgresStore};
use semafore_server::{ActionSpec, Actions};
use serde::Deserialize;
use serde_json::Value;
use std::sync::Arc;

/// Where actions are recorded and which keys may sign decisions.
#[pyclass(name = "ActionStore", module = "semafore._native", frozen)]
pub struct PyActionStore {
    store: Arc<dyn ActionStore>,
    verifier: DecisionVerifier,
    tenant: String,
    app: String,
    ttl_ms: u64,
    reconciliation_owner: String,
}

#[pymethods]
impl PyActionStore {
    /// Opens (or creates) the SQLite database at `path`, or connects to PostgreSQL when `path`
    /// is a `postgres://` URL (verified TLS unless `sslmode=disable`; `sslrootcert=` adds a
    /// CA bundle). `None` keeps actions in memory, for tests only. `decision_keys` is
    /// `kid=<base64url public key>[,...]`.
    ///
    /// `backend` is a Python object with the methods of `semafore.stores.StoreBackend`; it
    /// replaces `path`.
    #[new]
    #[pyo3(signature = (path, decision_keys, tenant, app, ttl_ms=300_000, reconciliation_owner="customer".to_owned(), backend=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        path: Option<String>,
        decision_keys: &str,
        tenant: String,
        app: String,
        ttl_ms: u64,
        reconciliation_owner: String,
        backend: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if tenant.is_empty() || app.is_empty() {
            return Err(value_err("tenant and app must not be empty"));
        }
        if ttl_ms == 0 {
            return Err(value_err("ttl_ms must be positive"));
        }
        let verifier = DecisionVerifier::from_config(decision_keys).map_err(value_err)?;
        if backend.is_some() && path.is_some() {
            return Err(value_err("give either a path or a backend, not both"));
        }
        let store: Arc<dyn ActionStore> = match (backend, path) {
            (Some(b), _) => Arc::new(DocStore::new(PyBackend::new(b))),
            (None, path) => match path {
                Some(url) if is_postgres_url(&url) => {
                    Arc::new(PostgresStore::from_url(&url).map_err(runtime_err)?)
                }
                Some(p) => Arc::new(SqliteStore::open(p).map_err(runtime_err)?),
                None => Arc::new(SqliteStore::in_memory().map_err(runtime_err)?),
            },
        };
        Ok(Self {
            store,
            verifier,
            tenant,
            app,
            ttl_ms,
            reconciliation_owner,
        })
    }

    /// Whether any decision key is configured (without one, `confirm` actions never run).
    #[getter]
    fn has_decision_keys(&self) -> bool {
        !self.verifier.is_empty()
    }
}

fn is_postgres_url(path: &str) -> bool {
    path.starts_with("postgres://") || path.starts_with("postgresql://")
}

impl PyActionStore {
    /// The runtime's view of this store for one deployed revision.
    pub(crate) fn actions(&self, revision: Option<&str>) -> Actions {
        let scope = Scope {
            tenant: self.tenant.clone(),
            app: self.app.clone(),
            revision: revision.unwrap_or("dev").to_owned(),
        };
        Actions::new(self.store.clone(), self.verifier.clone(), scope)
            .with_ttl(self.ttl_ms)
            .with_reconciliation_owner(self.reconciliation_owner.clone())
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum PolicyJson {
    Confirm,
    Permit { policy_version: String },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpecJson {
    name: String,
    description: String,
    parameters: Value,
    schema_version: u32,
    policy: PolicyJson,
    #[serde(default)]
    depends_on: Vec<String>,
    #[serde(default)]
    idempotency_window_ms: Option<u64>,
}

/// Parses the action list `Agent._spec` sends.
pub(crate) fn parse_specs(json: &str) -> Result<Vec<ActionSpec>, String> {
    let specs: Vec<SpecJson> = serde_json::from_str(json).map_err(|e| e.to_string())?;
    specs
        .into_iter()
        .map(|s| {
            let policy = match s.policy {
                PolicyJson::Confirm => Policy::Confirm,
                PolicyJson::Permit { policy_version } if !policy_version.is_empty() => {
                    Policy::Permit { policy_version }
                }
                PolicyJson::Permit { .. } => {
                    return Err(format!(
                        "action {}: a permit needs a policy_version",
                        s.name
                    ));
                }
            };
            let idempotency = match s.idempotency_window_ms {
                Some(window_ms) if window_ms > 0 => Idempotency::SameKey { window_ms },
                _ => Idempotency::None,
            };
            Ok(ActionSpec {
                name: s.name,
                description: s.description,
                parameters: s.parameters,
                schema_version: s.schema_version,
                policy,
                depends_on: s.depends_on,
                idempotency,
            })
        })
        .collect()
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ExecuteJson {
    Succeeded {
        #[serde(default)]
        result: Value,
        #[serde(default)]
        provider_ref: Option<String>,
    },
    Rejected {
        reason: String,
    },
    Unknown {
        reason: String,
    },
}

/// Reads `_execute_action`'s answer. Anything unreadable is an unknown outcome: the effect
/// may have happened, so the runtime must read back or reconcile, never assume.
pub(crate) fn execute_outcome(
    answer: Result<String, String>,
) -> Result<EffectOutcome, EffectError> {
    let text = answer.map_err(|reason| EffectError { reason })?;
    match serde_json::from_str::<ExecuteJson>(&text) {
        Ok(ExecuteJson::Succeeded {
            result,
            provider_ref,
        }) => Ok(EffectOutcome::Succeeded {
            result,
            provider_ref,
        }),
        Ok(ExecuteJson::Rejected { reason }) => Ok(EffectOutcome::Rejected { reason }),
        Ok(ExecuteJson::Unknown { reason }) => Err(EffectError { reason }),
        Err(e) => Err(EffectError {
            reason: format!("unreadable executor answer: {e}"),
        }),
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ReadbackJson {
    Found {
        #[serde(default)]
        result: Value,
        #[serde(default)]
        provider_ref: Option<String>,
    },
    Absent,
    Unavailable,
}

/// Reads `_readback_action`'s answer. Only an explicit `absent` means absent.
pub(crate) fn readback_outcome(answer: Result<String, String>) -> Readback {
    match answer.map(|t| serde_json::from_str::<ReadbackJson>(&t)) {
        Ok(Ok(ReadbackJson::Found {
            result,
            provider_ref,
        })) => Readback::Found(EffectOutcome::Succeeded {
            result,
            provider_ref,
        }),
        Ok(Ok(ReadbackJson::Absent)) => Readback::Absent,
        _ => Readback::Unavailable,
    }
}

fn secret(bytes: &[u8]) -> PyResult<[u8; 32]> {
    bytes
        .try_into()
        .map_err(|_| value_err("an Ed25519 secret key is 32 bytes"))
}

/// Signs a decision (JSON with the `Decision` fields) and returns the `sfd1.` token.
#[pyfunction]
pub fn sign_decision(decision_json: &str, key_id: &str, secret_key: &[u8]) -> PyResult<String> {
    let decision: Decision = serde_json::from_str(decision_json).map_err(value_err)?;
    decision::sign(&decision, key_id, &secret(secret_key)?).map_err(value_err)
}

/// The base64url public key for a 32-byte secret key.
#[pyfunction]
pub fn decision_public_key(secret_key: &[u8]) -> PyResult<String> {
    Ok(decision::public_key(&secret(secret_key)?))
}

/// The `sha256:<hex>` digest of arguments, as proposals carry it.
#[pyfunction]
pub fn action_digest(arguments_json: &str) -> PyResult<String> {
    let value: Value = serde_json::from_str(arguments_json).map_err(value_err)?;
    Ok(semafore_actions::digest(&value))
}
