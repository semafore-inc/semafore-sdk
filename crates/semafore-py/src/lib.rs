//! `semafore._native`: the Rust kernel exposed to Python.
//!
//! The kernel runs on a tokio runtime and never needs the GIL. Python agent code runs on one
//! asyncio loop. Calls into Python are submitted with `asyncio.run_coroutine_threadsafe` from a
//! blocking thread, so a handler that holds the GIL or blocks its loop delays only other
//! handlers, never an interrupt or the output fence. Values cross the boundary as JSON strings.

mod client;
mod hooks;
mod sim;

use hooks::PyHooks;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use semafore_core::reducer::TaskSpec;
use semafore_core::testing::{Transcript, run_transcript as run_core_transcript};
use semafore_models::{
    ChatMessage, ChatModel, ChatRequest, FakeModel, FakeSpeech, FakeStep, ModelEvent,
    OpenAiCompatible, OpenAiSpeech, SpeechModel,
};
use semafore_server::{Runtime, SessionHandle};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

fn runtime_err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn value_err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn parse_json(s: &str) -> PyResult<Value> {
    serde_json::from_str(s).map_err(value_err)
}

/// A streaming chat model implemented in Rust.
#[pyclass(name = "Model", module = "semafore._native", frozen)]
pub struct PyModel {
    inner: Arc<dyn ChatModel>,
}

#[pymethods]
impl PyModel {
    /// An OpenAI-compatible endpoint (OpenAI, vLLM, vLLM on Semafore). The key is read from
    /// the named environment variable inside Rust and never enters Python.
    #[staticmethod]
    #[pyo3(signature = (model, base_url, api_key_env=None))]
    fn openai_compatible(
        model: String,
        base_url: String,
        api_key_env: Option<String>,
    ) -> PyResult<Self> {
        let inner = match api_key_env {
            Some(env) => OpenAiCompatible::from_env(model, base_url, &env),
            None => OpenAiCompatible::new(model, base_url, None),
        }
        .map_err(value_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// A scripted model. `scripts_json` is a list of scripts, each a list of steps
    /// (`{"kind": "text"|"tool_call"|"echo", ...}`); with none it echoes the user.
    #[staticmethod]
    #[pyo3(signature = (scripts_json=None))]
    fn fake(scripts_json: Option<String>) -> PyResult<Self> {
        let scripts: Vec<Vec<FakeStep>> = match scripts_json {
            Some(s) => serde_json::from_str(&s).map_err(value_err)?,
            None => Vec::new(),
        };
        Ok(Self {
            inner: Arc::new(FakeModel::new(scripts)),
        })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_owned()
    }

    /// Completes `messages_json` (a list of `{"role", "content"}`) and returns the full text.
    /// Cancelling the awaitable stops the request.
    #[pyo3(signature = (messages_json, max_tokens=None))]
    fn complete<'py>(
        &self,
        py: Python<'py>,
        messages_json: String,
        max_tokens: Option<u32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let messages: Vec<ChatMessage> = serde_json::from_str(&messages_json).map_err(value_err)?;
        let model = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let cancel = CancellationToken::new();
            let _stop_on_drop = cancel.clone().drop_guard();
            let (tx, mut rx) = mpsc::channel(64);
            let request = ChatRequest {
                messages,
                max_tokens,
                ..Default::default()
            };
            let stream = tokio::spawn(model.stream(request, tx, cancel));
            let mut text = String::new();
            while let Some(event) = rx.recv().await {
                if let ModelEvent::Text(t) = event {
                    text.push_str(&t);
                }
            }
            stream.await.map_err(runtime_err)?.map_err(runtime_err)?;
            Ok(text)
        })
    }
}

/// A live session, as seen by agent code.
#[pyclass(name = "Session", module = "semafore._native", frozen)]
pub struct PySession {
    inner: SessionHandle,
}

#[pymethods]
impl PySession {
    #[getter]
    fn session_id(&self) -> String {
        self.inner.session_id().to_owned()
    }

    /// Requests a task. Never blocks; raises if the session ended or its inbox is full.
    #[pyo3(signature = (name, reads, lane, survives, deadline_ms=None, args_json=None))]
    fn spawn(
        &self,
        name: String,
        reads: Vec<String>,
        lane: String,
        survives: String,
        deadline_ms: Option<u64>,
        args_json: Option<String>,
    ) -> PyResult<()> {
        let spec = TaskSpec {
            name,
            reads,
            lane: serde_json::from_value(Value::String(lane)).map_err(value_err)?,
            deadline_ms,
            survives: serde_json::from_value(Value::String(survives)).map_err(value_err)?,
            args: match args_json {
                Some(s) => parse_json(&s)?,
                None => Value::Null,
            },
        };
        self.inner.spawn(spec).map_err(runtime_err)
    }

    /// Unconditional context write.
    fn commit(&self, key: String, value_json: String) -> PyResult<()> {
        self.inner
            .commit(key, parse_json(&value_json)?)
            .map_err(runtime_err)
    }

    fn get(&self, key: &str) -> Option<String> {
        self.inner.get(key).map(|v| v.to_string())
    }

    fn snapshot(&self) -> String {
        serde_json::to_string(&self.inner.snapshot()).unwrap_or_else(|_| "{}".into())
    }
}

/// A speech (text-to-speech) model implemented in Rust.
#[pyclass(name = "Speech", module = "semafore._native", frozen)]
pub struct PySpeech {
    inner: Arc<dyn SpeechModel>,
}

#[pymethods]
impl PySpeech {
    /// OpenAI-compatible `/audio/speech` returning raw PCM at `sample_rate` (OpenAI: 24 kHz).
    /// The key is read from the named environment variable inside Rust.
    #[staticmethod]
    #[pyo3(signature = (model, voice, base_url, api_key_env=None, sample_rate=24_000))]
    fn openai(
        model: String,
        voice: String,
        base_url: String,
        api_key_env: Option<String>,
        sample_rate: u32,
    ) -> PyResult<Self> {
        let inner = match api_key_env {
            Some(env) => OpenAiSpeech::from_env(model, voice, base_url, &env),
            None => OpenAiSpeech::new(model, voice, base_url, None),
        }
        .and_then(|m| m.with_sample_rate(sample_rate))
        .map_err(value_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// A deterministic tone, `ms_per_char` per character, for tests and offline development.
    #[staticmethod]
    #[pyo3(signature = (sample_rate=16_000, ms_per_char=10))]
    fn fake(sample_rate: u32, ms_per_char: u32) -> PyResult<Self> {
        if !(8_000..=48_000).contains(&sample_rate) {
            return Err(value_err("sample_rate must be 8000 to 48000 Hz"));
        }
        let inner = FakeSpeech {
            sample_rate,
            ms_per_char,
            ..FakeSpeech::default()
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_owned()
    }

    #[getter]
    fn sample_rate(&self) -> u32 {
        self.inner.format().sample_rate
    }
}

/// A speech detector for input audio tracks.
#[pyclass(name = "Vad", module = "semafore._native", frozen)]
pub struct PyVad {
    silero: semafore_media::silero::SileroModel,
}

#[pymethods]
impl PyVad {
    /// Loads a Silero VAD model (`silero_vad_16k_op15.onnx`, v5 or later) from `path`.
    #[staticmethod]
    fn silero(path: std::path::PathBuf) -> PyResult<Self> {
        semafore_media::silero::SileroModel::load(&path)
            .map(|silero| Self { silero })
            .map_err(value_err)
    }

    #[getter]
    fn name(&self) -> &'static str {
        "silero"
    }
}

/// Agent behaviour bound to the asyncio loop it runs on.
#[pyclass(name = "AgentSpec", module = "semafore._native", frozen)]
pub struct PyAgentSpec {
    model: Arc<dyn ChatModel>,
    speech: Option<Arc<dyn SpeechModel>>,
    vad: Option<semafore_media::silero::SileroModel>,
    hooks: Arc<PyHooks>,
    revision: Option<String>,
}

#[pymethods]
impl PyAgentSpec {
    /// `agent` provides the coroutines `_call_tool`, `_on_change` and `_run_task`;
    /// `tools_json` is a list of `{"name", "description", "parameters"}`.
    #[new]
    #[pyo3(signature = (model, agent, event_loop, system_prompt, tools_json, watched, revision=None, transcriber=false, speech=None, vad=None))]
    // Mirrors the keyword call in `Agent._spec`; a wrapper struct would only move the list.
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: &PyModel,
        agent: Py<PyAny>,
        event_loop: Py<PyAny>,
        system_prompt: String,
        tools_json: String,
        watched: Vec<String>,
        revision: Option<String>,
        transcriber: bool,
        speech: Option<&PySpeech>,
        vad: Option<&PyVad>,
    ) -> PyResult<Self> {
        let tools = serde_json::from_str(&tools_json).map_err(value_err)?;
        let hooks = PyHooks::new(
            agent,
            event_loop,
            system_prompt,
            tools,
            watched,
            transcriber,
        );
        Ok(Self {
            model: model.inner.clone(),
            speech: speech.map(|s| s.inner.clone()),
            vad: vad.map(|v| v.silero.clone()),
            hooks: Arc::new(hooks),
            revision,
        })
    }
}

/// A WebSocket server bound to an address.
#[pyclass(name = "Server", module = "semafore._native", frozen)]
pub struct PyServer {
    listener: Mutex<Option<std::net::TcpListener>>,
    addr: std::net::SocketAddr,
    stop: CancellationToken,
}

#[pymethods]
impl PyServer {
    /// Binds now, so the port is known before serving. With no arguments the address comes
    /// from `SEMAFORE_HOST` (default 127.0.0.1) and `PORT` (default 8765).
    #[staticmethod]
    #[pyo3(signature = (host=None, port=None))]
    fn bind(host: Option<String>, port: Option<u16>) -> PyResult<Self> {
        let mut addr = semafore_server::bind_addr_from_env().map_err(value_err)?;
        if let Some(h) = host {
            addr.set_ip(h.parse().map_err(value_err)?);
        }
        if let Some(p) = port {
            addr.set_port(p);
        }
        let listener = std::net::TcpListener::bind(addr).map_err(runtime_err)?;
        listener.set_nonblocking(true).map_err(runtime_err)?;
        let addr = listener.local_addr().map_err(runtime_err)?;
        Ok(Self {
            listener: Mutex::new(Some(listener)),
            addr,
            stop: CancellationToken::new(),
        })
    }

    #[getter]
    fn host(&self) -> String {
        self.addr.ip().to_string()
    }

    #[getter]
    fn port(&self) -> u16 {
        self.addr.port()
    }

    /// Serves `spec` until `stop()` is called or the awaitable is cancelled.
    fn serve<'py>(&self, py: Python<'py>, spec: &PyAgentSpec) -> PyResult<Bound<'py, PyAny>> {
        let listener = self
            .listener
            .lock()
            .map_err(runtime_err)?
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("this server is already serving"))?;
        let mut runtime = Runtime::new(spec.model.clone(), spec.hooks.clone());
        runtime.revision = spec.revision.clone();
        if let Some(speech) = &spec.speech {
            runtime = runtime.with_speech(speech.clone());
        }
        if let Some(silero) = &spec.vad {
            runtime.options.audio = runtime.options.audio.clone().with_silero(silero.clone());
        }
        let runtime = Arc::new(runtime);
        let stop = self.stop.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let _stop_on_drop = stop.clone().drop_guard();
            let listener = tokio::net::TcpListener::from_std(listener).map_err(runtime_err)?;
            semafore_server::serve(listener, runtime, stop)
                .await
                .map_err(runtime_err)
        })
    }

    fn stop(&self) {
        self.stop.cancel();
    }
}

/// Builds a binary audio frame: the 8-byte header (`semafore_protocol::binary`) + payload.
#[pyfunction]
fn encode_audio_frame<'py>(
    py: Python<'py>,
    binary_id: u16,
    seq: u32,
    payload: &[u8],
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    if seq == 0 {
        return Err(value_err("sequence numbers start at 1"));
    }
    let frame = semafore_core::protocol::binary::encode(binary_id, seq, payload);
    Ok(pyo3::types::PyBytes::new(py, &frame))
}

/// Parses an output audio frame (`audio.output`). Returns
/// `(binary_id, seq, generation, chunk_seq, last_in_chunk, payload)`; the payload is `s16le`
/// PCM or one Opus packet, as the session negotiated.
#[pyfunction]
fn decode_output_audio<'py>(
    py: Python<'py>,
    frame: &[u8],
) -> PyResult<(u16, u32, u64, u64, bool, Bound<'py, pyo3::types::PyBytes>)> {
    let f = semafore_core::protocol::binary::decode_output(frame).map_err(value_err)?;
    let payload = pyo3::types::PyBytes::new(py, f.payload);
    Ok((
        f.binary_id,
        f.seq,
        f.generation,
        f.chunk_seq,
        f.last_in_chunk,
        payload,
    ))
}

/// Runs a conformance transcript against the kernel. Returns a JSON report:
/// `{"name", "ok", "error", "frames"}`.
#[pyfunction]
fn run_transcript(transcript_json: &str) -> PyResult<String> {
    let t: Transcript = serde_json::from_str(transcript_json).map_err(value_err)?;
    let report = match run_core_transcript(&t) {
        Ok(run) => {
            serde_json::json!({"name": t.name, "ok": true, "error": null, "frames": run.frames})
        }
        Err(e) => serde_json::json!({"name": t.name, "ok": false, "error": e, "frames": []}),
    };
    Ok(report.to_string())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "PROTOCOL_VERSION",
        semafore_core::protocol::PROTOCOL_VERSION,
    )?;
    m.add_class::<PyModel>()?;
    m.add_class::<PySpeech>()?;
    m.add_class::<PyVad>()?;
    m.add_class::<PySession>()?;
    m.add_class::<PyAgentSpec>()?;
    m.add_class::<PyServer>()?;
    m.add_class::<client::PyClient>()?;
    m.add_function(wrap_pyfunction!(run_transcript, m)?)?;
    m.add_function(wrap_pyfunction!(encode_audio_frame, m)?)?;
    m.add_function(wrap_pyfunction!(decode_output_audio, m)?)?;
    m.add_class::<sim::PySimClock>()?;
    m.add_function(wrap_pyfunction!(sim::simulate, m)?)?;
    Ok(())
}
