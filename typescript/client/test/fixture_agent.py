"""Serves a scripted realtime agent for the TypeScript client tests; prints its URL, then waits.

Run with the SDK's Python environment (`sdk/python/.venv`). The default energy detector takes
any steady sound for speech, so a test tone is a spoken turn. Exits when stdin closes.
"""

from __future__ import annotations

import sys

import semafore as sf
from semafore.testing import serve_in_thread


def main() -> None:
    """Serves until the parent closes stdin."""
    agent = sf.Agent(
        "ts-client-fixture",
        sf.models.echo(),
        instructions="Fixture.",
        realtime=sf.models.fake_realtime(
            [
                {"kind": "say", "text": "Hello from the agent.", "ms_per_word": 60},
                {"kind": "say", "text": "I heard you speak.", "ms_per_word": 60},
                {"kind": "say", "text": " ".join(["long"] * 40), "ms_per_word": 100},
                {"kind": "say", "text": "Opus reply here.", "ms_per_word": 60},
            ]
        ),
        # A confirm action makes the runtime offer `action.proposal`; no test signs a decision,
        # so the key is thrown away.
        action_store=sf.ActionStore.in_memory(
            decision_keys=sf.actions.key_config("fixture", sf.actions.generate_key())
        ),
    )

    @agent.action
    async def book_table(ctx: sf.actions.ActionContext, table: int) -> None:
        """Books a table (never runs here: nothing is ever confirmed)."""

    async def describe(ctx: sf.TaskContext) -> None:
        still = ctx.image("camera")
        if still is None or not still.data.startswith(b"\xff\xd8\xff"):
            raise RuntimeError("no camera still")
        ctx.commit("camera.description", f"{still.codec} {len(still.data)} bytes")

    @agent.on("obs.camera")
    async def look(ctx: sf.Context, change: sf.Change) -> None:
        ctx.spawn(describe, reads=["obs.camera"])

    with serve_in_thread(agent) as url:
        print(url, flush=True)
        sys.stdin.read()


if __name__ == "__main__":
    main()
