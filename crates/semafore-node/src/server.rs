//! Serving an agent over WebSocket (and WebRTC when the platform assigns an ICE port).

use crate::hooks::{Cancel, Dispatch, DispatchArgs, JsBridge, JsHooks};
use crate::{Model, runtime_err, value_err};
use napi::bindgen_prelude::{Function, Promise, PromiseRaw};
use napi::{Env, Status};
use napi_derive::napi;
use semafore_models::ToolSpec;
use semafore_server::Runtime;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

/// The JavaScript dispatcher as napi receives it.
type DispatchFn<'f> = Function<'f, DispatchArgs, Promise<Option<String>>>;

/// What `AgentSpec` needs from the JavaScript agent.
#[napi(object)]
pub struct AgentOptions {
    pub system_prompt: String,
    /// `[{"name", "description", "parameters"}]`.
    pub tools_json: String,
    pub watched: Vec<String>,
    pub revision: Option<String>,
}

/// Agent behaviour bound to its JavaScript dispatcher.
#[napi]
pub struct AgentSpec {
    model: Arc<dyn semafore_models::ChatModel>,
    hooks: Arc<JsHooks>,
    revision: Option<String>,
}

#[napi]
impl AgentSpec {
    /// `dispatch(id, method, argsJson, session)` runs agent code and resolves to a string;
    /// `cancel(id)` aborts a call the runtime no longer needs.
    #[napi(constructor)]
    pub fn new(
        model: &Model,
        options: AgentOptions,
        dispatch: DispatchFn<'_>,
        cancel: Function<u32, ()>,
    ) -> napi::Result<Self> {
        let tools: Vec<ToolSpec> = serde_json::from_str(&options.tools_json).map_err(value_err)?;
        let dispatch: Dispatch = dispatch
            .build_threadsafe_function()
            .callee_handled::<false>()
            .weak::<true>()
            .build()?;
        let cancel: Cancel = cancel
            .build_threadsafe_function()
            .callee_handled::<false>()
            .weak::<true>()
            .build()?;
        let hooks = JsHooks {
            bridge: Arc::new(JsBridge::new(dispatch, cancel)),
            system_prompt: options.system_prompt,
            tools,
            watched: options.watched,
        };
        Ok(Self {
            model: model.inner.clone(),
            hooks: Arc::new(hooks),
            revision: options.revision,
        })
    }
}

/// A server bound to an address.
#[napi]
pub struct Server {
    listener: Mutex<Option<std::net::TcpListener>>,
    addr: std::net::SocketAddr,
    stop: CancellationToken,
}

#[napi]
impl Server {
    /// Binds now, so the port is known before serving. Without arguments the address comes
    /// from `SEMAFORE_HOST` (default 127.0.0.1) and `PORT` (default 8765).
    #[napi(factory)]
    pub fn bind(host: Option<String>, port: Option<u32>) -> napi::Result<Self> {
        let mut addr = semafore_server::bind_addr_from_env().map_err(value_err)?;
        if let Some(h) = host {
            addr.set_ip(h.parse().map_err(value_err)?);
        }
        if let Some(p) = port {
            addr.set_port(u16::try_from(p).map_err(value_err)?);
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

    #[napi(getter)]
    pub fn host(&self) -> String {
        self.addr.ip().to_string()
    }

    #[napi(getter)]
    pub fn port(&self) -> u32 {
        u32::from(self.addr.port())
    }

    /// Serves `spec` until `stop()`. Resolves when the server has stopped.
    #[napi(ts_return_type = "Promise<void>")]
    pub fn serve<'env>(
        &self,
        env: &'env Env,
        spec: &AgentSpec,
    ) -> napi::Result<PromiseRaw<'env, ()>> {
        let listener = self
            .listener
            .lock()
            .map_err(runtime_err)?
            .take()
            .ok_or_else(|| {
                napi::Error::new(Status::GenericFailure, "this server is already serving")
            })?;
        let mut runtime = Runtime::new(spec.model.clone(), spec.hooks.clone());
        runtime.revision = spec.revision.clone();
        // On Semafore the platform assigns the ICE UDP port; WebRTC then serves `/signal`.
        let webrtc = semafore_server::webrtc::WebRtcConfig::from_env().map_err(value_err)?;
        let stop = self.stop.clone();
        env.spawn_future(async move {
            let listener = tokio::net::TcpListener::from_std(listener).map_err(runtime_err)?;
            if let Some(config) = webrtc {
                let hub = semafore_server::webrtc::WebRtc::bind(config)
                    .await
                    .map_err(runtime_err)?;
                runtime = runtime.with_webrtc(hub);
            }
            semafore_server::serve(listener, Arc::new(runtime), stop)
                .await
                .map_err(runtime_err)
        })
    }

    #[napi]
    pub fn stop(&self) {
        self.stop.cancel();
    }
}
