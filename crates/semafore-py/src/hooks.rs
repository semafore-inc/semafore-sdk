//! [`AgentHooks`] implemented by a Python agent object on an asyncio loop.

use crate::PySession;
use crate::sim::ClockShared;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyCFunction, PyTuple};
use semafore_core::reducer::TaskOutcome;
use semafore_models::{BoxFuture, ToolCall, ToolSpec};
use semafore_server::{ActionSpec, AgentHooks, Change, SessionHandle, TaskRun, Utterance};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use tokio::sync::oneshot;

#[derive(Clone)]
pub struct PyHooks {
    agent: Arc<Py<PyAny>>,
    event_loop: Arc<Py<PyAny>>,
    system_prompt: String,
    tools: Vec<ToolSpec>,
    watched: Vec<String>,
    /// The agent registered `@agent.transcriber`.
    transcriber: bool,
    /// Durable actions declared with `@agent.action`.
    actions: Vec<ActionSpec>,
    /// Set only in `simulate`: Python is marked busy whenever work is posted to its loop.
    clock: Option<Arc<ClockShared>>,
}

impl PyHooks {
    pub fn new(
        agent: Py<PyAny>,
        event_loop: Py<PyAny>,
        system_prompt: String,
        tools: Vec<ToolSpec>,
        watched: Vec<String>,
        transcriber: bool,
        actions: Vec<ActionSpec>,
    ) -> Self {
        Self {
            agent: Arc::new(agent),
            event_loop: Arc::new(event_loop),
            system_prompt,
            tools,
            watched,
            transcriber,
            actions,
            clock: None,
        }
    }

    /// The same hooks, posting work through the simulation clock.
    pub(crate) fn with_clock(&self, clock: Arc<ClockShared>) -> Self {
        Self {
            clock: Some(clock),
            ..self.clone()
        }
    }

    /// Runs `agent.<method>(*args)` on the agent's loop and returns its string result.
    fn call<A>(&self, method: &'static str, args: A) -> BoxFuture<Result<String, String>>
    where
        A: for<'py> FnOnce(Python<'py>) -> PyResult<Bound<'py, PyTuple>> + Send + 'static,
    {
        call_on_loop(
            self.agent.clone(),
            self.event_loop.clone(),
            self.clock.clone(),
            method,
            args,
        )
    }
}

/// Runs `target.<method>(*args)` (a coroutine) on `event_loop` and returns its string result.
///
/// The GIL is taken only on a blocking thread, never on a runtime worker. Dropping the
/// returned future cancels the Python task.
pub(crate) fn call_on_loop<A>(
    target: Arc<Py<PyAny>>,
    event_loop: Arc<Py<PyAny>>,
    clock: Option<Arc<ClockShared>>,
    method: &'static str,
    args: A,
) -> BoxFuture<Result<String, String>>
where
    A: for<'py> FnOnce(Python<'py>) -> PyResult<Bound<'py, PyTuple>> + Send + 'static,
{
    Box::pin(async move {
        let (tx, rx) = oneshot::channel::<Result<String, String>>();
        let now = clock.as_ref().map(|c| c.elapsed_us());
        let posted_clock = clock.clone();
        let submitted = tokio::task::spawn_blocking(move || {
            let posted = Python::attach(|py| submit(py, &target, &event_loop, method, args, tx));
            if let (Some(c), Some(now)) = (posted_clock, now) {
                c.mark_busy(now);
            }
            posted
        })
        .await;
        let future = match submitted {
            Ok(Ok(f)) => PendingCall(Some(Arc::new(f)), clock),
            Ok(Err(e)) => return Err(e),
            Err(e) => return Err(format!("could not reach Python: {e}")),
        };
        let result = rx
            .await
            .unwrap_or_else(|_| Err("the Python handler was dropped".into()));
        future.finish();
        result
    })
}

/// Submits the coroutine and wires its completion to `tx`. Returns the concurrent future.
fn submit<A>(
    py: Python<'_>,
    agent: &Py<PyAny>,
    event_loop: &Py<PyAny>,
    method: &'static str,
    args: A,
    tx: oneshot::Sender<Result<String, String>>,
) -> Result<Py<PyAny>, String>
where
    A: for<'py> FnOnce(Python<'py>) -> PyResult<Bound<'py, PyTuple>>,
{
    let run = || -> PyResult<Py<PyAny>> {
        let coro = agent.bind(py).call_method1(method, args(py)?)?;
        let asyncio = py.import("asyncio")?;
        let future =
            asyncio.call_method1("run_coroutine_threadsafe", (coro, event_loop.bind(py)))?;
        let tx = Mutex::new(Some(tx));
        let done = PyCFunction::new_closure(
            py,
            None,
            None,
            move |a: &Bound<'_, PyTuple>, _| -> PyResult<()> {
                let f = a.get_item(0)?;
                let result = match f.call_method0("result") {
                    Ok(v) if v.is_none() => Ok(String::new()),
                    Ok(v) => v.extract::<String>().map_err(|e| e.to_string()),
                    Err(e) => Err(e.to_string()),
                };
                if let Some(tx) = tx.lock().ok().and_then(|mut t| t.take()) {
                    let _ = tx.send(result);
                }
                Ok(())
            },
        )?;
        future.call_method1("add_done_callback", (done,))?;
        Ok(future.unbind())
    };
    run().map_err(|e| e.to_string())
}

/// Cancels the Python future if dropped before it finished.
struct PendingCall(Option<Arc<Py<PyAny>>>, Option<Arc<ClockShared>>);

impl PendingCall {
    fn finish(mut self) {
        self.0 = None;
    }
}

impl Drop for PendingCall {
    fn drop(&mut self) {
        let Some(future) = self.0.take() else { return };
        let clock = self.1.take();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let now = clock.as_ref().map(|c| c.elapsed_us());
            handle.spawn_blocking(move || {
                Python::attach(|py| {
                    let _ = future.bind(py).call_method0("cancel");
                });
                if let (Some(c), Some(now)) = (clock, now) {
                    c.mark_busy(now);
                }
            });
        }
    }
}

fn session(py: Python<'_>, handle: SessionHandle) -> PyResult<Bound<'_, PySession>> {
    Bound::new(py, PySession { inner: handle })
}

impl AgentHooks for PyHooks {
    fn system_prompt(&self) -> String {
        self.system_prompt.clone()
    }

    fn tools(&self) -> Vec<ToolSpec> {
        self.tools.clone()
    }

    fn watched(&self) -> Vec<String> {
        self.watched.clone()
    }

    fn actions(&self) -> Vec<ActionSpec> {
        self.actions.clone()
    }

    fn execute_action(
        &self,
        request: semafore_actions::EffectRequest,
        handle: SessionHandle,
    ) -> BoxFuture<Result<semafore_actions::EffectOutcome, semafore_actions::EffectError>> {
        let body = serde_json::json!({
            "action_id": request.action_id,
            "tenant": request.tenant,
            "schema_version": request.schema_version,
            "arguments": request.arguments,
            "effect_key": request.effect_key,
            "attempt": request.attempt,
        })
        .to_string();
        let fut = self.call("_execute_action", move |py| {
            PyTuple::new(
                py,
                [
                    request.name.into_pyobject(py)?.into_any(),
                    body.into_pyobject(py)?.into_any(),
                    session(py, handle)?.into_any(),
                ],
            )
        });
        Box::pin(async move { crate::actions::execute_outcome(fut.await) })
    }

    fn readback_action(
        &self,
        name: String,
        effect_key: String,
        handle: SessionHandle,
    ) -> BoxFuture<semafore_actions::Readback> {
        let fut = self.call("_readback_action", move |py| {
            PyTuple::new(
                py,
                [
                    name.into_pyobject(py)?.into_any(),
                    effect_key.into_pyobject(py)?.into_any(),
                    session(py, handle)?.into_any(),
                ],
            )
        });
        Box::pin(async move { crate::actions::readback_outcome(fut.await) })
    }

    fn call_tool(&self, call: ToolCall, handle: SessionHandle) -> BoxFuture<Result<Value, String>> {
        let fut = self.call("_call_tool", move |py| {
            PyTuple::new(
                py,
                [
                    call.name.into_pyobject(py)?.into_any(),
                    call.arguments.into_pyobject(py)?.into_any(),
                    session(py, handle)?.into_any(),
                ],
            )
        });
        Box::pin(async move {
            let s = fut.await?;
            Ok(serde_json::from_str(&s).unwrap_or(Value::String(s)))
        })
    }

    fn on_change(&self, change: Change, handle: SessionHandle) -> BoxFuture<()> {
        let fut = self.call("_on_change", move |py| {
            PyTuple::new(
                py,
                [
                    change.key.into_pyobject(py)?.into_any(),
                    change.version.into_pyobject(py)?.into_any(),
                    change.context_version.into_pyobject(py)?.into_any(),
                    change.value.to_string().into_pyobject(py)?.into_any(),
                    session(py, handle)?.into_any(),
                ],
            )
        });
        Box::pin(async move {
            if let Err(e) = fut.await {
                eprintln!("semafore: change handler failed: {e}");
            }
        })
    }

    fn transcribe(
        &self,
        utterance: Utterance,
        handle: SessionHandle,
    ) -> BoxFuture<Result<Option<String>, String>> {
        if !self.transcriber {
            return Box::pin(async { Ok(None) });
        }
        let pcm: Vec<u8> = utterance
            .samples
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let fut = self.call("_transcribe", move |py| {
            PyTuple::new(
                py,
                [
                    utterance.track_id.into_pyobject(py)?.into_any(),
                    PyBytes::new(py, &pcm).into_any(),
                    utterance.sample_rate.into_pyobject(py)?.into_any(),
                    utterance.start_us.into_pyobject(py)?.into_any(),
                    utterance.end_us.into_pyobject(py)?.into_any(),
                    session(py, handle)?.into_any(),
                ],
            )
        });
        Box::pin(async move {
            let s = fut.await?;
            serde_json::from_str::<Option<String>>(&s)
                .map_err(|e| format!("transcriber must return text or None: {e}"))
        })
    }

    fn run_task(&self, task: TaskRun, handle: SessionHandle) -> BoxFuture<TaskOutcome> {
        let deps = serde_json::to_string(&task.deps).unwrap_or_else(|_| "[]".into());
        let fut = self.call("_run_task", move |py| {
            PyTuple::new(
                py,
                [
                    task.wire_id.into_pyobject(py)?.into_any(),
                    task.name.into_pyobject(py)?.into_any(),
                    task.args.to_string().into_pyobject(py)?.into_any(),
                    deps.into_pyobject(py)?.into_any(),
                    session(py, handle)?.into_any(),
                ],
            )
        });
        Box::pin(async move {
            match fut.await {
                Ok(s) => serde_json::from_str(&s).unwrap_or_else(|e| TaskOutcome::Failed {
                    reason: format!("invalid task outcome: {e}"),
                }),
                Err(reason) => TaskOutcome::Failed { reason },
            }
        })
    }
}
