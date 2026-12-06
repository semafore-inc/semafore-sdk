//! Durable-action storage written in Python: any object with the six methods of
//! `semafore.stores.StoreBackend`, behind the Rust [`StoreBackend`] trait. The D4 rules stay
//! in Rust ([`semafore_actions::DocStore`]); Python only stores documents and names.
//!
//! Calls come from the store's blocking threads and take the GIL for the duration of the
//! call. A Python exception becomes [`StoreError::Unavailable`], so dispatch fails closed.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};
use semafore_actions::conformance::check_backend;
use semafore_actions::{Saved, StoreBackend, StoreError, Stored, Summary};
use std::sync::Arc;

pub(crate) struct PyBackend {
    obj: Py<PyAny>,
}

impl PyBackend {
    pub(crate) fn new(obj: Py<PyAny>) -> Self {
        Self { obj }
    }

    fn call<T>(
        &self,
        method: &str,
        args: impl for<'py> FnOnce(Python<'py>) -> PyResult<Bound<'py, PyTuple>>,
        read: impl for<'py> FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
    ) -> Result<T, StoreError> {
        Python::attach(|py| {
            let args = args(py)?;
            let out = self.obj.bind(py).call_method1(method, args)?;
            read(&out)
        })
        .map_err(|e| StoreError::Unavailable(format!("store backend {method}: {e}")))
    }

    fn sessions(&self, method: &str, arg: String) -> Result<Vec<String>, StoreError> {
        self.call(
            method,
            |py| PyTuple::new(py, [arg]),
            |out| out.extract::<Vec<String>>(),
        )
    }
}

impl StoreBackend for PyBackend {
    fn load(&self, session_id: &str) -> Result<Option<Stored>, StoreError> {
        let id = session_id.to_owned();
        self.call(
            "load",
            |py| PyTuple::new(py, [id]),
            |out| {
                if out.is_none() {
                    return Ok(None);
                }
                let (version, doc): (u64, Bound<'_, PyBytes>) = out.extract()?;
                Ok(Some(Stored {
                    version,
                    doc: doc.as_bytes().to_vec(),
                }))
            },
        )
    }

    fn save(
        &self,
        session_id: &str,
        expected: Option<u64>,
        doc: &[u8],
        summary: &Summary,
    ) -> Result<Saved, StoreError> {
        self.call(
            "save",
            |py| {
                PyTuple::new(
                    py,
                    [
                        session_id.into_pyobject(py)?.into_any(),
                        expected.into_pyobject(py)?.into_any(),
                        PyBytes::new(py, doc).into_any(),
                        summary.tenant.as_deref().into_pyobject(py)?.into_any(),
                        summary.next_expiry_ms.into_pyobject(py)?.into_any(),
                        pyo3::types::PyBool::new(py, summary.unresolved)
                            .to_owned()
                            .into_any(),
                    ],
                )
            },
            |out| {
                Ok(if out.extract::<bool>()? {
                    Saved::Ok
                } else {
                    Saved::Conflict
                })
            },
        )
    }

    fn reserve(&self, name: &str, session_id: &str) -> Result<String, StoreError> {
        let (n, s) = (name.to_owned(), session_id.to_owned());
        self.call(
            "reserve",
            |py| PyTuple::new(py, [n, s]),
            |out| out.extract::<String>(),
        )
    }

    fn lookup(&self, name: &str) -> Result<Option<String>, StoreError> {
        let n = name.to_owned();
        self.call(
            "lookup",
            |py| PyTuple::new(py, [n]),
            |out| out.extract::<Option<String>>(),
        )
    }

    fn expiring(&self, now_ms: u64) -> Result<Vec<String>, StoreError> {
        self.call(
            "expiring",
            |py| PyTuple::new(py, [now_ms]),
            |out| out.extract::<Vec<String>>(),
        )
    }

    fn unresolved(&self, tenant: &str) -> Result<Vec<String>, StoreError> {
        self.sessions("unresolved", tenant.to_owned())
    }
}

/// Runs the backend test kit against the database `open()` connects to (a new backend
/// object per call) and returns `[(check, failure or None), ...]`.
#[pyfunction]
pub(crate) fn check_store_backend<'py>(
    py: Python<'py>,
    open: Py<PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let opener = move || -> Arc<dyn StoreBackend> {
        let obj = Python::attach(|py| open.call0(py));
        match obj {
            Ok(obj) => Arc::new(PyBackend::new(obj)),
            Err(e) => panic!("open() failed: {e}"),
        }
    };
    let report = py.detach(|| check_backend(&opener));
    let rows = report
        .checks
        .into_iter()
        .map(|c| (c.name, c.failure))
        .collect::<Vec<_>>();
    PyList::new(py, rows)
}
