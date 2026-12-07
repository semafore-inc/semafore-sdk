//! [`AgentHooks`] implemented by a JavaScript agent.
//!
//! The runtime calls agent code through one JavaScript function, `dispatch(id, method,
//! argsJson, session)`, which returns a promise of a string (or nothing). Values cross as
//! JSON strings, as in the Python binding. When Rust drops a pending call (an interrupt
//! cancelled the task, the session ended), `cancel(id)` is called so the JavaScript side can
//! abort it. Agent code runs on the Node event loop; the kernel never waits on it to fence
//! output or handle an interrupt.
//!
//! Both functions are weak: they never keep Node alive. A serving server does (the package's
//! `serve` holds the loop until `stop`), so a session that outlives its server cannot.

use crate::session::Session;
use napi::Status;
use napi::bindgen_prelude::{FnArgs, Promise};
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use semafore_core::reducer::TaskOutcome;
use semafore_models::{BoxFuture, ToolCall, ToolSpec};
use semafore_server::{AgentHooks, Change, SessionHandle, TaskRun};
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// `(id, method, argsJson, session)`.
pub type DispatchArgs = FnArgs<(u32, String, String, Option<Session>)>;
pub type Dispatch =
    ThreadsafeFunction<DispatchArgs, Promise<Option<String>>, DispatchArgs, Status, false, true>;
pub type Cancel = ThreadsafeFunction<u32, (), u32, Status, false, true>;

/// The JavaScript side of an agent.
pub struct JsBridge {
    dispatch: Dispatch,
    cancel: Cancel,
    next: AtomicU32,
}

impl JsBridge {
    pub fn new(dispatch: Dispatch, cancel: Cancel) -> Self {
        Self {
            dispatch,
            cancel,
            next: AtomicU32::new(1),
        }
    }

    /// Calls `method` in JavaScript and waits for its string result. Dropping the future
    /// cancels the JavaScript call.
    pub fn call(
        self: &Arc<Self>,
        method: &'static str,
        args: String,
        session: Option<SessionHandle>,
    ) -> BoxFuture<Result<Option<String>, String>> {
        let bridge = self.clone();
        Box::pin(async move {
            let id = bridge.next.fetch_add(1, Ordering::Relaxed);
            let mut guard = CancelOnDrop {
                bridge: Some(bridge.clone()),
                id,
            };
            let session = session.map(Session::new);
            let promise = bridge
                .dispatch
                .call_async((id, method.to_owned(), args, session).into())
                .await
                .map_err(|e| format!("could not reach JavaScript: {e}"))?;
            let result = promise.await.map_err(|e| e.reason.clone());
            guard.bridge = None;
            result
        })
    }
}

struct CancelOnDrop {
    bridge: Option<Arc<JsBridge>>,
    id: u32,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(bridge) = self.bridge.take() {
            let _ = bridge
                .cancel
                .call(self.id, ThreadsafeFunctionCallMode::NonBlocking);
        }
    }
}

/// Agent behaviour declared in JavaScript.
pub struct JsHooks {
    pub bridge: Arc<JsBridge>,
    pub system_prompt: String,
    pub tools: Vec<ToolSpec>,
    pub watched: Vec<String>,
}

impl AgentHooks for JsHooks {
    fn system_prompt(&self) -> String {
        self.system_prompt.clone()
    }

    fn tools(&self) -> Vec<ToolSpec> {
        self.tools.clone()
    }

    fn watched(&self) -> Vec<String> {
        self.watched.clone()
    }

    fn call_tool(&self, call: ToolCall, handle: SessionHandle) -> BoxFuture<Result<Value, String>> {
        let args = serde_json::json!({"name": call.name, "arguments": call.arguments}).to_string();
        let fut = self.bridge.call("callTool", args, Some(handle));
        Box::pin(async move {
            let s = fut.await?.unwrap_or_default();
            Ok(serde_json::from_str(&s).unwrap_or(Value::String(s)))
        })
    }

    fn on_change(&self, change: Change, handle: SessionHandle) -> BoxFuture<()> {
        let args = serde_json::json!({
            "key": change.key,
            "version": change.version,
            "context_version": change.context_version,
            "value": change.value,
        })
        .to_string();
        let fut = self.bridge.call("onChange", args, Some(handle));
        Box::pin(async move {
            if let Err(e) = fut.await {
                eprintln!("semafore: change handler failed: {e}");
            }
        })
    }

    fn run_task(&self, task: TaskRun, handle: SessionHandle) -> BoxFuture<TaskOutcome> {
        let args = serde_json::json!({
            "task_id": task.wire_id,
            "name": task.name,
            "args": task.args,
            "deps": task.deps,
        })
        .to_string();
        let fut = self.bridge.call("runTask", args, Some(handle));
        Box::pin(async move {
            match fut.await {
                Ok(Some(s)) => serde_json::from_str(&s).unwrap_or_else(|e| TaskOutcome::Failed {
                    reason: format!("invalid task outcome: {e}"),
                }),
                Ok(None) => TaskOutcome::Failed {
                    reason: "the task returned no outcome".into(),
                },
                Err(reason) => TaskOutcome::Failed { reason },
            }
        })
    }
}
