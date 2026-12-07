//! `@semafore-inc/runtime`'s native module: the Rust kernel exposed to Node.js (Plan 30 S4).
//!
//! The kernel runs on napi's tokio runtime. JavaScript agent code runs on the Node event
//! loop and is reached through a thread-safe function, so a slow handler delays only other
//! handlers, never an interrupt or the output fence. Values cross as JSON strings, as in the
//! Python binding, so both bindings share one wire shape.

mod hooks;
mod server;
mod session;

use napi_derive::napi;
use semafore_core::testing::{Transcript, run_transcript as run_core_transcript};
use semafore_models::{ChatModel, FakeModel, FakeStep, OpenAiCompatible};
use serde_json::Value;
use std::sync::Arc;

pub use server::{AgentOptions, AgentSpec, Server};
pub use session::{Image, Session};

pub(crate) fn runtime_err(e: impl std::fmt::Display) -> napi::Error {
    napi::Error::new(napi::Status::GenericFailure, e.to_string())
}

pub(crate) fn value_err(e: impl std::fmt::Display) -> napi::Error {
    napi::Error::new(napi::Status::InvalidArg, e.to_string())
}

pub(crate) fn parse_json(s: &str) -> napi::Result<Value> {
    serde_json::from_str(s).map_err(value_err)
}

/// The runtime protocol version this kernel speaks.
#[napi]
pub fn protocol_version() -> String {
    semafore_core::protocol::PROTOCOL_VERSION.to_owned()
}

/// A streaming chat model implemented in Rust.
#[napi]
pub struct Model {
    pub(crate) inner: Arc<dyn ChatModel>,
}

#[napi]
impl Model {
    /// An OpenAI-compatible endpoint (OpenAI, vLLM, vLLM on Semafore). The key is read from
    /// the named environment variable inside Rust and never enters JavaScript.
    #[napi(factory)]
    pub fn openai_compatible(
        model: String,
        base_url: String,
        api_key_env: Option<String>,
        vision: Option<bool>,
    ) -> napi::Result<Self> {
        let inner = match api_key_env {
            Some(env) => OpenAiCompatible::from_env(model, base_url, &env),
            None => OpenAiCompatible::new(model, base_url, None),
        }
        .map_err(value_err)?
        .with_vision(vision.unwrap_or(false));
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// A scripted model: a JSON list of scripts, each a list of steps
    /// (`{"kind": "text"|"tool_call"|"echo"|"images", ...}`); with none it echoes the user.
    #[napi(factory)]
    pub fn fake(scripts_json: Option<String>, vision: Option<bool>) -> napi::Result<Self> {
        let scripts: Vec<Vec<FakeStep>> = match scripts_json {
            Some(s) => serde_json::from_str(&s).map_err(value_err)?,
            None => Vec::new(),
        };
        Ok(Self {
            inner: Arc::new(FakeModel::new(scripts).with_vision(vision.unwrap_or(false))),
        })
    }

    #[napi(getter)]
    pub fn name(&self) -> String {
        self.inner.name().to_owned()
    }
}

/// Runs a conformance transcript against the kernel. Returns a JSON report:
/// `{"name", "ok", "error", "frames"}`.
#[napi]
pub fn run_transcript(transcript_json: String) -> napi::Result<String> {
    let t: Transcript = serde_json::from_str(&transcript_json).map_err(value_err)?;
    let report = match run_core_transcript(&t) {
        Ok(run) => {
            serde_json::json!({"name": t.name, "ok": true, "error": null, "frames": run.frames})
        }
        Err(e) => serde_json::json!({"name": t.name, "ok": false, "error": e, "frames": []}),
    };
    Ok(report.to_string())
}
