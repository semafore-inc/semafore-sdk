"""World models through the Python binding: the native fake and worlds written in Python."""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

import semafore as sf
from semafore.client import connect_agent
from semafore.testing import serve_in_thread


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=30))


def agent(world) -> sf.Agent:
    return sf.Agent("host", sf.models.fake([]), world=world)


async def next_of(conn, kind: str, *, match=lambda f: True) -> dict:
    async for frame in conn:
        if frame["type"] == kind and match(frame):
            return frame
    raise AssertionError(f"connection closed before {kind}")


def world_frame(match=lambda p: True):
    return lambda f: match(f["payload"])


class Painter(sf.worlds.WorldProvider):
    """Paints ``episode:prompt:action`` as the frame, at 40 fps."""

    name = "painter"
    codec = "png"
    width, height, fps = 4, 4, 40
    action_schema: ClassVar[dict[str, Any]] = {"type": "string"}
    started: list[tuple[int, str | None]]

    def __init__(self, fail_on: str | None = None) -> None:
        self.started = []
        self.fail_on = fail_on

    async def run(self, stream: sf.worlds.WorldStream) -> None:
        episode = 0
        while await stream.tick():
            if stream.episode != episode:
                episode = stream.episode
                self.started.append((episode, stream.prompt))
            action = stream.action
            if action is not None and action.value == self.fail_on:
                raise RuntimeError("cannot paint that")
            text = f"{episode}:{stream.prompt}:{action.value if action else '-'}"
            stream.send(text.encode())


OPTS = {"optional": ("world.stream",)}


def test_the_fake_world_streams_and_follows_actions():
    with serve_in_thread(agent(sf.worlds.fake(50))) as url:

        async def main():
            async with await connect_agent(url, **OPTS) as conn:
                assert conn.world["model"] == "fake-world"
                assert conn.world["fps"] == 50
                status = await next_of(conn, "world.status")
                assert status["payload"] == {"episode": 1, "state": "running"}
                first = await next_of(conn, "world.frame")
                assert first["payload"]["episode"] == 1
                seq = conn.world_action({"move": "left"})
                f = await next_of(
                    conn, "world.frame", match=world_frame(lambda p: p["action_seq"] == seq)
                )
                assert f["payload"]["data"][2] == seq
                conn.world_reset()
                await next_of(conn, "world.status", match=lambda f: f["payload"]["episode"] == 2)
                f = await next_of(conn, "world.frame")
                assert f["payload"]["episode"] == 2

        run(main())


def test_a_python_world_sees_actions_prompts_and_pauses():
    painter = Painter()
    with serve_in_thread(agent(painter)) as url:

        async def main():
            async with await connect_agent(url, **OPTS) as conn:
                assert (conn.world["model"], conn.world["codec"]) == ("painter", "png")
                assert conn.world["capabilities"]["action_schema"] == {"type": "string"}
                f = await next_of(conn, "world.frame")
                assert f["payload"]["data"] == b"1:None:-"
                seq = conn.world_action("jump")
                f = await next_of(
                    conn, "world.frame", match=world_frame(lambda p: p["action_seq"] == seq)
                )
                assert f["payload"]["data"] == b"1:None:jump"

                conn.world_reset(prompt="a forest", seed=4)
                await next_of(conn, "world.status", match=lambda f: f["payload"]["episode"] == 2)
                f = await next_of(conn, "world.frame")
                assert f["payload"]["data"] == b"2:a forest:jump"
                assert painter.started == [(1, None), (2, "a forest")]

                conn.world_pause()
                await next_of(
                    conn, "world.status", match=lambda f: f["payload"]["state"] == "paused"
                )
                # Frames already in flight may still arrive; then the stream is quiet.
                seen = 0
                try:
                    async with asyncio.timeout(0.4):
                        async for frame in conn:
                            seen += frame["type"] == "world.frame"
                except TimeoutError:
                    pass
                assert seen <= 6, f"{seen} frames while paused"
                conn.world_resume()
                await next_of(conn, "world.frame")

        run(main())


def test_a_failing_python_world_closes_the_stream():
    with serve_in_thread(agent(Painter(fail_on="boom"))) as url:

        async def main():
            async with await connect_agent(url, **OPTS) as conn:
                await next_of(conn, "world.frame")
                conn.world_action("boom")
                closed = await next_of(
                    conn, "world.status", match=lambda f: f["payload"]["state"] == "closed"
                )
                assert "cannot paint that" in closed["payload"]["reason"]

        run(main())


def test_without_world_stream_the_session_has_no_world():
    with serve_in_thread(agent(sf.worlds.fake(50))) as url:

        async def main():
            async with await connect_agent(url) as conn:
                assert conn.world is None
                conn.world_action("x")
                err = await next_of(conn, "runtime.error")
                assert err["payload"]["code"] == "invalid_world_command"

        run(main())
