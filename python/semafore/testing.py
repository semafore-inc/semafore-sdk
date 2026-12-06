"""Testing helpers: conformance transcripts and an in-process agent server."""

from __future__ import annotations

import asyncio
import json
import logging
import selectors
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import _native
from .agent import Agent
from .runner import serve

__all__ = [
    "SimFrame",
    "check_store_backend",
    "run_conformance",
    "run_transcript",
    "serve_in_thread",
    "simulate",
]


def check_store_backend(open_backend: Callable[[], Any]) -> dict[str, str | None]:
    """Runs the durable-action backend test kit against your :class:`semafore.stores.StoreBackend`.

    ``open_backend()`` must return a new backend object on the same, initially empty
    database each time it is called (the kit opens several, as separate runtimes would).
    Returns ``{check: None if it passed, else what went wrong}``; trust a backend with real
    effects only when every value is ``None``.
    """
    return dict(_native.check_store_backend(open_backend))


def run_transcript(transcript: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Runs one conformance transcript against the Rust kernel.

    Returns ``{"name", "ok", "error", "frames"}``.
    """
    if isinstance(transcript, dict):
        text = json.dumps(transcript)
    else:
        text = Path(transcript).read_text()
    return json.loads(_native.run_transcript(text))


def run_conformance(directory: str | Path) -> list[dict[str, Any]]:
    """Runs every ``*.json`` transcript in ``directory``."""
    return [run_transcript(p) for p in sorted(Path(directory).glob("*.json"))]


@contextmanager
def serve_in_thread(agent: Agent, *, host: str = "127.0.0.1", port: int = 0) -> Iterator[str]:
    """Serves ``agent`` on its own asyncio loop in a background thread; yields the URL.

    Handlers run on that loop, so they cannot block the caller's loop (and vice versa).
    """
    ready = threading.Event()
    box: dict[str, Any] = {}

    def on_ready(server: _native.Server) -> None:
        box["server"] = server
        ready.set()

    def main() -> None:
        try:
            asyncio.run(serve(agent, host=host, port=port, ready=on_ready))
        except BaseException as e:  # surfaced to the caller below
            box["error"] = e
            ready.set()

    thread = threading.Thread(target=main, name=f"semafore-{agent.name}", daemon=True)
    thread.start()
    if not ready.wait(timeout=10):
        raise TimeoutError("the agent server did not start")
    if "error" in box:
        raise box["error"]
    server: _native.Server = box["server"]
    try:
        yield f"ws://{server.host}:{server.port}/agent"
    finally:
        server.stop()
        thread.join(timeout=10)


# ---- virtual-clock simulation ---------------------------------------------------------------

SimFrame = dict[str, Any]
"""``{"at_ms": int, "frame": dict}``: a server frame and the virtual time it was sent."""

_log = logging.getLogger("semafore.testing")
_POLL_S = 0.002  # real-time slice for noticing wakeups that did not come through the clock


class _VirtualSelector(selectors.BaseSelector):
    """Wraps the loop's real selector; waits on the kernel clock instead of real time."""

    def __init__(self, clock: _native.SimClock) -> None:
        self._real = selectors.DefaultSelector()
        self._clock = clock

    def register(self, fileobj, events, data=None):  # type: ignore[no-untyped-def]
        return self._real.register(fileobj, events, data)

    def unregister(self, fileobj):  # type: ignore[no-untyped-def]
        return self._real.unregister(fileobj)

    def modify(self, fileobj, events, data=None):  # type: ignore[no-untyped-def]
        return self._real.modify(fileobj, events, data)

    def get_map(self):  # type: ignore[no-untyped-def]
        return self._real.get_map()

    def close(self) -> None:
        self._real.close()

    def select(self, timeout: float | None = None):  # type: ignore[no-untyped-def]
        clock = self._clock
        if timeout == 0 or clock.stopped:
            return self._real.select(timeout)
        seen = clock.work_seq()
        ready = self._real.select(0)
        if ready:
            return ready
        if not clock.idle(seen, None if timeout is None else clock.now() + timeout):
            return self._real.select(0)  # work arrived while we looked
        while not clock.wait_busy(_POLL_S):
            ready = self._real.select(0)
            if ready:
                clock.mark_busy_external()
                return ready
        return self._real.select(0)


class _VirtualLoop(asyncio.SelectorEventLoop):
    """An asyncio loop whose time is the kernel's virtual clock."""

    def __init__(self, clock: _native.SimClock) -> None:
        super().__init__(_VirtualSelector(clock))
        self._clock = clock

    def time(self) -> float:
        return self._clock.now()


def simulate(
    agent: Agent,
    steps: Sequence[dict[str, Any]],
    *,
    until_ms: int | None = None,
    session_id: str = "sess_1",
) -> list[SimFrame]:
    """Runs one session of ``agent`` on a virtual clock and returns the frames it sent.

    ``steps`` use the conformance transcript format: ``{"at_ms": n, "event": "client",
    "frame": {...}}`` and the other reducer events (``spawn_task``, ``commit``, ...); ``expect``
    fields are ignored. The run ends at ``until_ms`` (default: the last step plus 5 s).

    Handlers run on an asyncio loop whose ``time()`` is the kernel clock, so
    ``asyncio.sleep(10)`` takes no real time and the result is the same on every run. Time
    advances only while Python is idle. Waiting on something outside the simulation (a real
    HTTP model, a network call) works but is not deterministic: use fake models.
    """
    steps = list(steps)
    if until_ms is None:
        until_ms = max((int(s["at_ms"]) for s in steps), default=0) + 5000
    clock = _native.SimClock()
    loop = _VirtualLoop(clock)
    started = threading.Event()

    def main() -> None:
        asyncio.set_event_loop(loop)
        loop.call_soon(started.set)
        loop.run_forever()

    thread = threading.Thread(target=main, name=f"semafore-sim-{agent.name}", daemon=True)
    thread.start()
    if not started.wait(timeout=10):
        raise TimeoutError("the simulation loop did not start")
    try:
        spec = agent._spec(loop)
        out = _native.simulate(spec, clock, json.dumps(steps), until_ms, session_id)
    finally:
        _shut_down(loop, thread)
    return json.loads(out)


_DRAIN_S = 5.0  # real seconds cancelled handlers get to finish their cleanup


async def _drain() -> None:
    """Cancels the handlers still running when the simulation ends and lets them clean up."""
    me = asyncio.current_task()
    tasks = [t for t in asyncio.all_tasks() if t is not me]
    for t in tasks:
        if not t.cancelling():  # already cancelled by the session; let its cleanup run
            t.cancel()
    if tasks:
        await asyncio.wait(tasks, timeout=_DRAIN_S)
    await asyncio.get_running_loop().shutdown_asyncgens()


def _shut_down(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    """Drains the loop (its clock now runs in real time), then stops and closes it."""
    try:
        asyncio.run_coroutine_threadsafe(_drain(), loop).result(timeout=_DRAIN_S + 5)
    except Exception as e:  # a handler that ignores cancellation: stop the loop anyway
        _log.warning("simulation handlers did not finish after cancellation: %r", e)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=10)
    if not thread.is_alive():
        loop.close()
