//! Deterministic simulation on a virtual clock: `semafore.testing.simulate` (Plan 30 S1).
//!
//! The session driver runs on a current-thread tokio runtime whose clock is paused, so time
//! advances only when nothing is runnable. Python agent code runs on a virtual asyncio loop
//! (`semafore.testing`) whose `time()` reads this clock. The two schedulers share one rule:
//! **virtual time may advance only while Python is idle.**
//!
//! - While Python is busy, a `spawn_blocking` waiter is running, and tokio never auto-advances
//!   a paused clock while a blocking task runs (tokio ≥ 1.27).
//! - When the Python loop has nothing ready it reports `idle(deadline)`; the waiter returns and
//!   tokio may advance, at most to that deadline, where the clock wakes Python.
//! - Before Rust hands Python new work (a handler call or a cancellation) it marks Python busy,
//!   so time cannot jump between the hand-off and Python noticing it.
//!
//! Python awaiting something outside this runtime (a real network call, `Model.complete` on an
//! HTTP model) is noticed by polling the loop's selector, and virtual time may have moved while
//! it waited. Simulations are deterministic with fake models and pure-Python handlers.
//!
//! - `idle` is refused if work arrived after Python last looked (`work_seq`), so the race
//!   "Python found nothing; Rust posts and marks busy; Python reports idle" cannot hide work.
//! - tokio timers have millisecond resolution, so a Python timer fires at its deadline rounded up
//!   to the next whole millisecond.
//! - After the simulation stops, the clock continues in real time from where it ended, so
//!   cancelled handlers can finish their cleanup.

use crate::PyAgentSpec;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use semafore_core::reducer::SessionConfig;
use semafore_core::testing::Step;
use semafore_server::{SessionOptions, start_session};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Duration;
use tokio::time::Instant;

#[derive(Debug)]
struct ClockState {
    /// Python is running callbacks or has work queued.
    busy: bool,
    /// Virtual microseconds since the simulation started, as last published to Python.
    now_us: u64,
    /// Virtual time at which the idle Python loop has its next timer.
    deadline_us: Option<u64>,
    /// Bumped whenever work is handed to Python.
    work_seq: u64,
    /// When the simulation stopped; Python's time then continues in real time.
    stopped_at: Option<std::time::Instant>,
}

/// State shared by the tokio side and the Python loop thread.
#[derive(Debug)]
pub(crate) struct ClockShared {
    state: Mutex<ClockState>,
    changed: Condvar,
    /// Wakes the clock task when Python became busy without a timer firing.
    work: tokio::sync::Notify,
    start: OnceLock<Instant>,
}

impl ClockShared {
    fn new() -> Self {
        Self {
            state: Mutex::new(ClockState {
                busy: true,
                now_us: 0,
                deadline_us: None,
                work_seq: 0,
                stopped_at: None,
            }),
            changed: Condvar::new(),
            work: tokio::sync::Notify::new(),
            start: OnceLock::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ClockState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Virtual microseconds elapsed. Call only on the simulation runtime.
    pub(crate) fn elapsed_us(&self) -> u64 {
        self.start.get().map_or(0, |s| {
            u64::try_from(s.elapsed().as_micros()).unwrap_or(u64::MAX)
        })
    }

    /// Marks Python busy and publishes `now_us`. Called after work was posted to the loop.
    pub(crate) fn mark_busy(&self, now_us: u64) {
        let mut st = self.lock();
        st.busy = true;
        st.work_seq += 1;
        st.now_us = st.now_us.max(now_us);
        drop(st);
        self.changed.notify_all();
        self.work.notify_one();
    }

    /// Blocks until Python is idle (or the simulation stopped); returns its next deadline.
    fn wait_idle(&self) -> Option<u64> {
        let mut st = self.lock();
        while st.busy && st.stopped_at.is_none() {
            st = self.changed.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.deadline_us
    }

    fn stop(&self) {
        let mut st = self.lock();
        st.stopped_at.get_or_insert_with(std::time::Instant::now);
        drop(st);
        self.changed.notify_all();
        self.work.notify_one();
    }

    fn is_stopped(&self) -> bool {
        self.lock().stopped_at.is_some()
    }
}

/// Drives Python's notion of time: runs for the whole simulation.
async fn clock_task(shared: Arc<ClockShared>) {
    let start = *shared.start.get().expect("clock started");
    loop {
        let waiter = shared.clone();
        // Inhibits auto-advance until Python is idle.
        let deadline = match tokio::task::spawn_blocking(move || waiter.wait_idle()).await {
            Ok(d) => d,
            Err(_) => return,
        };
        if shared.is_stopped() {
            return;
        }
        match deadline {
            Some(d) => {
                tokio::select! {
                    _ = tokio::time::sleep_until(start + Duration::from_micros(d)) => {
                        let now = shared.elapsed_us();
                        let mut st = shared.lock();
                        if !st.busy {
                            st.busy = true;
                            st.now_us = st.now_us.max(now);
                            drop(st);
                            shared.changed.notify_all();
                        }
                    }
                    _ = shared.work.notified() => {}
                }
            }
            None => shared.work.notified().await,
        }
    }
}

/// The virtual clock as seen by the Python loop.
#[pyclass(name = "SimClock", module = "semafore._native", frozen)]
pub struct PySimClock {
    pub(crate) shared: Arc<ClockShared>,
}

#[pymethods]
impl PySimClock {
    #[new]
    fn new() -> Self {
        Self {
            shared: Arc::new(ClockShared::new()),
        }
    }

    /// Virtual seconds since the simulation started (real time continues after it stops).
    fn now(&self) -> f64 {
        let st = self.shared.lock();
        let after = st.stopped_at.map_or(0.0, |t| t.elapsed().as_secs_f64());
        st.now_us as f64 / 1e6 + after
    }

    /// How many times work has been handed to Python. Read it before checking for ready work.
    fn work_seq(&self) -> u64 {
        self.shared.lock().work_seq
    }

    /// The loop has nothing ready. `deadline` is its next timer in virtual seconds. Returns
    /// false, leaving Python busy, when work arrived after `seen_seq` was read.
    #[pyo3(signature = (seen_seq, deadline=None))]
    fn idle(&self, seen_seq: u64, deadline: Option<f64>) -> bool {
        let mut st = self.shared.lock();
        if st.work_seq != seen_seq {
            return false;
        }
        st.busy = false;
        st.deadline_us = deadline.map(|d| (d.max(0.0) * 1e6).ceil() as u64);
        drop(st);
        self.shared.changed.notify_all();
        true
    }

    /// Waits up to `timeout` real seconds for Python to be woken. True when woken or stopped.
    fn wait_busy(&self, py: Python<'_>, timeout: f64) -> bool {
        let shared = self.shared.clone();
        py.detach(move || {
            let st = shared.lock();
            let (st, _) = shared
                .changed
                .wait_timeout_while(st, Duration::from_secs_f64(timeout.max(0.0)), |s| {
                    !s.busy && s.stopped_at.is_none()
                })
                .unwrap_or_else(|e| e.into_inner());
            st.busy || st.stopped_at.is_some()
        })
    }

    /// The loop found work that did not come through the clock (an external wakeup).
    fn mark_busy_external(&self) {
        let now = self.shared.lock().now_us;
        self.shared.mark_busy(now);
    }

    #[getter]
    fn stopped(&self) -> bool {
        self.shared.is_stopped()
    }
}

/// Runs one session on the virtual clock. `steps_json` uses the conformance step format
/// (`{"at_ms", "event", ...}`; `expect` fields are ignored). Returns the server frames as JSON:
/// `[{"at_ms": n, "frame": {...}}]`.
#[pyfunction]
#[pyo3(signature = (spec, clock, steps_json, until_ms, session_id="sess_1".to_owned()))]
pub fn simulate(
    py: Python<'_>,
    spec: &PyAgentSpec,
    clock: &PySimClock,
    steps_json: &str,
    until_ms: u64,
    session_id: String,
) -> PyResult<String> {
    let steps: Vec<Step> =
        serde_json::from_str(steps_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if let Some(late) = steps.iter().find(|s| s.at_ms > until_ms) {
        return Err(PyValueError::new_err(format!(
            "step at {} ms is after until_ms={until_ms}",
            late.at_ms
        )));
    }
    let shared = clock.shared.clone();
    let model = spec.model.clone();
    let hooks = Arc::new(spec.hooks.with_clock(shared.clone()));
    py.detach(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let out = rt.block_on(async move {
            let start = Instant::now();
            shared
                .start
                .set(start)
                .map_err(|_| PyRuntimeError::new_err("a SimClock runs one simulation"))?;
            let clock = tokio::spawn(clock_task(shared.clone()));
            let mut session = start_session(
                SessionOptions::new(SessionConfig::new(session_id)),
                model,
                hooks,
            );
            let mut frames = Vec::new();
            let mut steps = steps.into_iter().peekable();
            let end = start + Duration::from_millis(until_ms);
            loop {
                let next = steps
                    .peek()
                    .map_or(end, |s| start + Duration::from_millis(s.at_ms));
                tokio::select! {
                    biased;
                    f = session.frames.recv() => match f {
                        Some(f) => frames.push(serde_json::json!({
                            "at_ms": u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                            "frame": f,
                        })),
                        None => break,
                    },
                    _ = tokio::time::sleep_until(next) => match steps.next() {
                        Some(step) => {
                            if session.events.send(step.event).await.is_err() {
                                break;
                            }
                        }
                        None => break,
                    },
                }
            }
            session.close();
            shared.stop();
            let _ = (&mut session.task).await;
            let _ = clock.await;
            Ok::<_, PyErr>(serde_json::Value::Array(frames).to_string())
        });
        // Pending cancellations are posted from blocking tasks; never wait on them forever.
        rt.shutdown_timeout(Duration::from_secs(5));
        out
    })
}
