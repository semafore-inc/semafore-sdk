"""Running an agent as a WebSocket server."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable

from . import _native
from .agent import Agent

__all__ = ["run", "serve"]

log = logging.getLogger("semafore")


async def serve(
    agent: Agent,
    *,
    host: str | None = None,
    port: int | None = None,
    ready: Callable[[_native.Server], None] | None = None,
) -> None:
    """Serves ``agent`` until cancelled.

    The address defaults to ``SEMAFORE_HOST`` (127.0.0.1) and ``PORT`` (8765). Bind
    ``0.0.0.0`` only inside a container.
    """
    server = _native.Server.bind(host, port)
    spec = agent._spec(asyncio.get_running_loop(), os.environ.get("SEMAFORE_REVISION"))
    log.info("%s listening on ws://%s:%d", agent.name, server.host, server.port)
    if ready is not None:
        ready(server)
    await server.serve(spec)


def run(agent: Agent, *, host: str | None = None, port: int | None = None) -> None:
    """Serves ``agent`` until interrupted (Ctrl-C)."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    try:
        asyncio.run(serve(agent, host=host, port=port))
    except KeyboardInterrupt:
        pass
