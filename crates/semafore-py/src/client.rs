//! A minimal WebSocket client, so the Python client needs no third-party packages.

use crate::runtime_err;
use futures_util::{SinkExt, StreamExt};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::Arc;
use tokio::sync::{Mutex, mpsc};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{HeaderName, HeaderValue};
use tokio_util::sync::CancellationToken;

/// Text frames in and out of one WebSocket connection.
#[pyclass(name = "Client", module = "semafore._native", frozen)]
pub struct PyClient {
    outgoing: mpsc::Sender<String>,
    incoming: Arc<Mutex<mpsc::Receiver<String>>>,
    closed: CancellationToken,
}

#[pymethods]
impl PyClient {
    /// Connects to `url` (`ws://` or `wss://`) with optional extra headers, such as a grant.
    #[staticmethod]
    #[pyo3(signature = (url, headers=None))]
    fn connect<'py>(
        py: Python<'py>,
        url: String,
        headers: Option<Vec<(String, String)>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut request = url.into_client_request().map_err(runtime_err)?;
        for (k, v) in headers.unwrap_or_default() {
            let name = HeaderName::from_bytes(k.as_bytes()).map_err(runtime_err)?;
            let value = HeaderValue::from_str(&v).map_err(runtime_err)?;
            request.headers_mut().insert(name, value);
        }
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let (ws, _) = tokio_tungstenite::connect_async(request)
                .await
                .map_err(runtime_err)?;
            let (mut sink, mut stream) = ws.split();
            let (out_tx, mut out_rx) = mpsc::channel::<String>(256);
            let (in_tx, in_rx) = mpsc::channel::<String>(4096);
            let closed = CancellationToken::new();
            let token = closed.clone();
            tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = token.cancelled() => {
                            let _ = sink.send(Message::Close(None)).await;
                            break;
                        }
                        out = out_rx.recv() => {
                            let Some(text) = out else { break };
                            if sink.send(Message::Text(text.into())).await.is_err() {
                                break;
                            }
                        }
                        msg = stream.next() => match msg {
                            Some(Ok(Message::Text(t))) => {
                                if in_tx.send(t.to_string()).await.is_err() {
                                    break;
                                }
                            }
                            Some(Ok(Message::Close(frame))) => {
                                let reason = frame.map(|f| f.reason.to_string()).unwrap_or_default();
                                let close = serde_json::json!({"type": "transport.closed", "reason": reason});
                                let _ = in_tx.send(close.to_string()).await;
                                break;
                            }
                            Some(Ok(_)) => {}
                            Some(Err(_)) | None => break,
                        }
                    }
                }
                token.cancel();
            });
            Ok(PyClient {
                outgoing: out_tx,
                incoming: Arc::new(Mutex::new(in_rx)),
                closed,
            })
        })
    }

    /// Queues a text frame. Raises if the connection is closed or 256 frames are queued.
    fn send(&self, text: String) -> PyResult<()> {
        self.outgoing
            .try_send(text)
            .map_err(|e| PyRuntimeError::new_err(format!("cannot send: {e}")))
    }

    /// The next text frame, or `None` once the connection is closed.
    fn recv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let incoming = self.incoming.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            Ok(incoming.lock().await.recv().await)
        })
    }

    fn close(&self) {
        self.closed.cancel();
    }

    #[getter]
    fn closed(&self) -> bool {
        self.closed.is_cancelled()
    }
}
