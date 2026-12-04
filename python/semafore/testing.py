"""Testing helpers: conformance transcripts and an in-process agent server."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import _native
from .agent import Agent
from .runner import serve

__all__ = ["run_conformance", "run_transcript", "serve_in_thread"]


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
