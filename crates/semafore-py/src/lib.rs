//! `semafore._native`: the Rust kernel exposed to Python.
//!
//! The kernel runs on a tokio runtime and never needs the GIL. Python agent code runs on one
//! asyncio loop. Calls into Python are submitted with `asyncio.run_coroutine_threadsafe` from a
//! blocking thread, so a handler that holds the GIL or blocks its loop delays only other
//! handlers, never an interrupt or the output fence. Values cross the boundary as JSON strings.

mod actions;
mod client;
mod hooks;
mod provider;
mod sim;
mod store_backend;
mod world;

use hooks::PyHooks;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use semafore_core::reducer::TaskSpec;
use semafore_core::testing::{Transcript, run_transcript as run_core_transcript};
use semafore_models::{
    ChatMessage, ChatModel, ChatRequest, FakeModel, FakeRealtime, FakeReply, FakeSpeech, FakeStep,
    GeminiLive, ModelEvent, OpenAiCompatible, OpenAiRealtime, OpenAiSpeech, RealtimeFormat,
    RealtimeModel, SpeechModel, ToolCall, VllmOmni,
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
    #[pyo3(signature = (model, base_url, api_key_env=None, vision=false))]
    fn openai_compatible(
        model: String,
        base_url: String,
        api_key_env: Option<String>,
        vision: bool,
    ) -> PyResult<Self> {
        let inner = match api_key_env {
            Some(env) => OpenAiCompatible::from_env(model, base_url, &env),
            None => OpenAiCompatible::new(model, base_url, None),
        }
        .map_err(value_err)?
        .with_vision(vision);
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// A chat model written in Python. `provider` has the coroutine `_stream(request_json,
    /// sink)`, run on `event_loop` (the agent's loop).
    #[staticmethod]
    #[pyo3(signature = (provider, event_loop, name, tool_calls=false, vision=false))]
    fn python(
        provider: Py<PyAny>,
        event_loop: Py<PyAny>,
        name: String,
        tool_calls: bool,
        vision: bool,
    ) -> Self {
        Self {
            inner: Arc::new(provider::PyChatModel::new(
                provider, event_loop, name, tool_calls, vision,
            )),
        }
    }

    /// A scripted model. `scripts_json` is a list of scripts, each a list of steps
    /// (`{"kind": "text"|"tool_call"|"echo", ...}`); with none it echoes the user.
    #[staticmethod]
    #[pyo3(signature = (scripts_json=None, vision=false))]
    fn fake(scripts_json: Option<String>, vision: bool) -> PyResult<Self> {
        let scripts: Vec<Vec<FakeStep>> = match scripts_json {
            Some(s) => serde_json::from_str(&s).map_err(value_err)?,
            None => Vec::new(),
        };
        Ok(Self {
            inner: Arc::new(FakeModel::new(scripts).with_vision(vision)),
        })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_owned()
    }

    /// Completes `messages_json` (a list of `{"role", "content"}`) and returns the full text.
    /// Cancelling the awaitable stops the request.
    #[pyo3(signature = (messages_json, max_tokens=None, context_json=None))]
    fn complete<'py>(
        &self,
        py: Python<'py>,
        messages_json: String,
        max_tokens: Option<u32>,
        context_json: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let messages: Vec<ChatMessage> = serde_json::from_str(&messages_json).map_err(value_err)?;
        let context = match context_json {
            Some(s) => serde_json::from_str::<Option<semafore_models::ProviderContext>>(&s)
                .map_err(value_err)?,
            None => None,
        };
        let model = self.inner.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let cancel = CancellationToken::new();
            let _stop_on_drop = cancel.clone().drop_guard();
            let (tx, mut rx) = mpsc::channel(64);
            let request = ChatRequest {
                messages,
                max_tokens,
                context,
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

    #[getter]
    fn request_context(&self) -> String {
        serde_json::to_string(&self.inner.request_context()).unwrap_or_else(|_| "null".into())
    }

    #[pyo3(signature = (topic, data_json, task_id=None))]
    fn publish(&self, topic: String, data_json: String, task_id: Option<String>) -> PyResult<()> {
        if data_json.len() > semafore_core::protocol::MAX_APP_EVENT_BYTES {
            return Err(value_err("application event exceeds 16 KiB"));
        }
        let id = match task_id {
            Some(id) => Some(
                semafore_core::task::parse_task_id(&id)
                    .ok_or_else(|| value_err("invalid native task ID"))?,
            ),
            None => None,
        };
        self.inner
            .publish(topic, parse_json(&data_json)?, id)
            .map_err(runtime_err)
    }

    fn get(&self, key: &str) -> Option<String> {
        self.inner.get(key).map(|v| v.to_string())
    }

    fn snapshot(&self) -> String {
        serde_json::to_string(&self.inner.snapshot()).unwrap_or_else(|_| "{}".into())
    }

    /// The camera still recorded as `obs.<track_id>`, while kept:
    /// `(seq, captured_at_ms, codec, bytes)`, or `None`.
    fn image<'py>(
        &self,
        py: Python<'py>,
        track_id: &str,
    ) -> Option<(u64, u64, &'static str, Bound<'py, pyo3::types::PyBytes>)> {
        let image = self.inner.image(track_id)?;
        let data = pyo3::types::PyBytes::new(py, &image.data);
        Some((image.seq, image.captured_at_ms, image.codec.as_str(), data))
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

    /// A speech model written in Python. `provider` has the coroutine
    /// `_synthesize(request_json, sink)`, run on `event_loop` (the agent's loop).
    #[staticmethod]
    fn python(
        provider: Py<PyAny>,
        event_loop: Py<PyAny>,
        name: String,
        sample_rate: u32,
    ) -> PyResult<Self> {
        if !(8_000..=48_000).contains(&sample_rate) {
            return Err(value_err("sample_rate must be 8000 to 48000 Hz"));
        }
        Ok(Self {
            inner: Arc::new(provider::PySpeechModel::new(
                provider,
                event_loop,
                name,
                sample_rate,
            )),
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

/// A realtime duplex model: hears utterances and speaks replies itself.
#[pyclass(name = "Realtime", module = "semafore._native", frozen)]
pub struct PyRealtime {
    inner: Arc<dyn RealtimeModel>,
    voice: Option<String>,
}

#[pymethods]
impl PyRealtime {
    /// OpenAI Realtime over WebSocket. The key is read from the named environment variable
    /// inside Rust; `transcribe_model=None` turns user transcripts off; `vision` shows camera
    /// frames as images.
    #[staticmethod]
    #[pyo3(signature = (model, url, api_key_env=None, voice=None, transcribe_model=None, vision=false))]
    fn openai(
        model: String,
        url: String,
        api_key_env: Option<String>,
        voice: Option<String>,
        transcribe_model: Option<String>,
        vision: bool,
    ) -> PyResult<Self> {
        if !(url.starts_with("wss://") || url.starts_with("ws://")) {
            return Err(value_err("url must start with wss:// or ws://"));
        }
        let key = api_key_env.and_then(|env| std::env::var(env).ok());
        let mut inner = OpenAiRealtime::new(model, url, key);
        inner.transcribe_model = transcribe_model;
        inner.vision = vision;
        Ok(Self {
            inner: Arc::new(inner),
            voice,
        })
    }

    /// Gemini Live (Gemini Developer API) over WebSocket. The key is read from the named
    /// environment variable inside Rust and sent in `x-goog-api-key`.
    #[staticmethod]
    #[pyo3(signature = (model, url, api_key_env=None, voice=None, transcripts=true))]
    fn gemini(
        model: String,
        url: String,
        api_key_env: Option<String>,
        voice: Option<String>,
        transcripts: bool,
    ) -> PyResult<Self> {
        if !(url.starts_with("wss://") || url.starts_with("ws://")) {
            return Err(value_err("url must start with wss:// or ws://"));
        }
        let key = api_key_env.and_then(|env| std::env::var(env).ok());
        let mut inner = GeminiLive::new(model, url, key);
        inner.transcripts = transcripts;
        Ok(Self {
            inner: Arc::new(inner),
            voice,
        })
    }

    /// Semafore's vLLM-Omni engine over its duplex WebSocket, pinned to an immutable
    /// `engine_revision`. An optional bearer key is read from the named environment variable.
    #[staticmethod]
    #[pyo3(signature = (model, url, engine_revision, api_key_env=None, voice=None, ref_audio=None, input_rate=16000, output_rate=24000, truncate=true, tool_calls=false))]
    #[allow(clippy::too_many_arguments)]
    fn vllm_omni(
        model: String,
        url: String,
        engine_revision: String,
        api_key_env: Option<String>,
        voice: Option<String>,
        ref_audio: Option<String>,
        input_rate: u32,
        output_rate: u32,
        truncate: bool,
        tool_calls: bool,
    ) -> PyResult<Self> {
        if input_rate == 0 || output_rate == 0 {
            return Err(value_err("audio rates must be positive"));
        }
        let key = api_key_env.and_then(|env| std::env::var(env).ok());
        let mut inner = VllmOmni::new(model, url, engine_revision, key)
            .map_err(|e| value_err(e.to_string()))?;
        inner.format = RealtimeFormat {
            input_rate,
            output_rate,
        };
        inner.caps.truncate = truncate;
        inner.caps.tool_calls = tool_calls;
        inner.ref_audio = ref_audio;
        Ok(Self {
            inner: Arc::new(inner),
            voice,
        })
    }

    /// A scripted model for tests: `replies_json` is a list of `{"kind": "say", "text",
    /// "ms_per_word"}`, `{"kind": "tool_call", "id", "name", "arguments"}` or
    /// `{"kind": "fail", "reason"}`; after the script every reply says "ok".
    #[staticmethod]
    fn fake(replies_json: String) -> PyResult<Self> {
        let raw: Vec<serde_json::Value> = serde_json::from_str(&replies_json).map_err(value_err)?;
        let replies = raw.iter().map(fake_reply).collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            inner: Arc::new(FakeRealtime::new(replies)),
            voice: None,
        })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name().to_owned()
    }

    #[getter]
    fn input_rate(&self) -> u32 {
        self.inner.format().input_rate
    }

    #[getter]
    fn output_rate(&self) -> u32 {
        self.inner.format().output_rate
    }
}

fn fake_reply(v: &serde_json::Value) -> PyResult<FakeReply> {
    let text = |k: &str| {
        v.get(k)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
    };
    match text("kind").as_deref() {
        Some("say") => Ok(FakeReply::Say {
            text: text("text").ok_or_else(|| value_err("say needs text"))?,
            ms_per_word: v
                .get("ms_per_word")
                .and_then(serde_json::Value::as_u64)
                .map_or(Ok(100), u32::try_from)
                .map_err(value_err)?,
        }),
        Some("tool_call") => Ok(FakeReply::Call(ToolCall {
            id: text("id").unwrap_or_else(|| "call_1".into()),
            name: text("name").ok_or_else(|| value_err("tool_call needs name"))?,
            arguments: v
                .get("arguments")
                .map_or_else(|| "{}".to_owned(), serde_json::Value::to_string),
        })),
        Some("fail") => Ok(FakeReply::Fail(
            text("reason").unwrap_or_else(|| "failed".into()),
        )),
        other => Err(value_err(format!(
            "unknown fake realtime reply kind {other:?}"
        ))),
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
    realtime: Option<(Arc<dyn RealtimeModel>, Option<String>)>,
    world: Option<Arc<dyn semafore_models::world::WorldModel>>,
    vad: Option<semafore_media::silero::SileroModel>,
    hooks: Arc<PyHooks>,
    revision: Option<String>,
    actions: Option<Py<actions::PyActionStore>>,
}

#[pymethods]
impl PyAgentSpec {
    /// `agent` provides the coroutines `_call_tool`, `_on_change` and `_run_task`;
    /// `tools_json` is a list of `{"name", "description", "parameters"}`; `actions_json` lists
    /// durable actions (`_execute_action` / `_readback_action`), recorded in `action_store`.
    #[new]
    #[pyo3(signature = (model, agent, event_loop, system_prompt, tools_json, watched, revision=None, transcriber=false, speech=None, vad=None, realtime=None, actions_json="[]".to_owned(), action_store=None, world=None))]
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
        realtime: Option<&PyRealtime>,
        actions_json: String,
        action_store: Option<Py<actions::PyActionStore>>,
        world: Option<&world::PyWorld>,
    ) -> PyResult<Self> {
        let tools = serde_json::from_str(&tools_json).map_err(value_err)?;
        let specs = actions::parse_specs(&actions_json).map_err(value_err)?;
        if !specs.is_empty() && action_store.is_none() {
            return Err(value_err("actions need an action store"));
        }
        let hooks = PyHooks::new(
            agent,
            event_loop,
            system_prompt,
            tools,
            watched,
            transcriber,
            specs,
        );
        Ok(Self {
            model: model.inner.clone(),
            speech: speech.map(|s| s.inner.clone()),
            realtime: realtime.map(|r| (r.inner.clone(), r.voice.clone())),
            world: world.map(|w| w.inner.clone()),
            vad: vad.map(|v| v.silero.clone()),
            hooks: Arc::new(hooks),
            revision,
            actions: action_store,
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
        if let Some((realtime, voice)) = &spec.realtime {
            runtime = runtime.with_realtime(realtime.clone());
            if voice.is_some() {
                runtime.options.speech.voice = voice.clone();
            }
        }
        if let Some(world) = &spec.world {
            runtime = runtime.with_world(world.clone());
        }
        if let Some(silero) = &spec.vad {
            runtime.options.audio = runtime.options.audio.clone().with_silero(silero.clone());
        }
        if let Some(store) = &spec.actions {
            runtime = runtime.with_actions(store.get().actions(spec.revision.as_deref()));
        }
        // On Semafore the platform assigns the ICE UDP port; WebRTC then serves `/signal`.
        let webrtc = semafore_server::webrtc::WebRtcConfig::from_env().map_err(value_err)?;
        let stop = self.stop.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let _stop_on_drop = stop.clone().drop_guard();
            let listener = tokio::net::TcpListener::from_std(listener).map_err(runtime_err)?;
            if let Some(config) = webrtc {
                let hub = semafore_server::webrtc::WebRtc::bind(config)
                    .await
                    .map_err(runtime_err)?;
                runtime = runtime.with_webrtc(hub);
            }
            let runtime = Arc::new(runtime);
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

/// Builds a camera still frame (`video.input`): the 16-byte header + one encoded image.
#[pyfunction]
fn encode_image_frame<'py>(
    py: Python<'py>,
    binary_id: u16,
    seq: u32,
    captured_at_ms: u64,
    payload: &[u8],
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    if seq == 0 {
        return Err(value_err("sequence numbers start at 1"));
    }
    let frame = semafore_core::protocol::binary::encode_image(
        &semafore_core::protocol::binary::ImageFrame {
            binary_id,
            seq,
            captured_at_ms,
            payload,
        },
    );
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

/// Parses a world frame: `(binary_id, episode, seq, action_seq or None, pts_ms, payload)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn decode_world_frame<'py>(
    py: Python<'py>,
    frame: &[u8],
) -> PyResult<(
    u16,
    u64,
    u64,
    Option<u64>,
    u64,
    Bound<'py, pyo3::types::PyBytes>,
)> {
    let f = semafore_core::protocol::binary::decode_world(frame).map_err(value_err)?;
    let payload = pyo3::types::PyBytes::new(py, f.payload);
    Ok((
        f.binary_id,
        f.episode,
        f.seq,
        f.action_seq,
        f.pts_ms,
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
    m.add_class::<PyRealtime>()?;
    m.add_class::<world::PyWorld>()?;
    m.add_class::<world::PyWorldStream>()?;
    m.add_class::<PyVad>()?;
    m.add_class::<provider::PySink>()?;
    m.add_class::<PySession>()?;
    m.add_class::<PyAgentSpec>()?;
    m.add_class::<PyServer>()?;
    m.add_class::<actions::PyActionStore>()?;
    m.add_function(wrap_pyfunction!(actions::sign_decision, m)?)?;
    m.add_function(wrap_pyfunction!(store_backend::check_store_backend, m)?)?;
    m.add_function(wrap_pyfunction!(actions::decision_public_key, m)?)?;
    m.add_function(wrap_pyfunction!(actions::action_digest, m)?)?;
    m.add_class::<client::PyClient>()?;
    m.add_function(wrap_pyfunction!(run_transcript, m)?)?;
    m.add_function(wrap_pyfunction!(encode_audio_frame, m)?)?;
    m.add_function(wrap_pyfunction!(encode_image_frame, m)?)?;
    m.add_function(wrap_pyfunction!(decode_output_audio, m)?)?;
    m.add_function(wrap_pyfunction!(decode_world_frame, m)?)?;
    m.add_class::<sim::PySimClock>()?;
    m.add_function(wrap_pyfunction!(sim::simulate, m)?)?;
    Ok(())
}
