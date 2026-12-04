from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Literal

import pytest
import semafore as sf
from semafore._schema import parameters_schema
from semafore.client import RuntimeRefused, connect_agent
from semafore.testing import run_conformance, serve_in_thread

CONFORMANCE = Path(__file__).resolve().parents[3] / "protocol" / "runtime" / "conformance"


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=30))


async def frames_until(conn, kind: str, *, match=lambda f: True) -> list[dict]:
    out = []
    async for frame in conn:
        out.append(frame)
        if frame["type"] == kind and match(frame):
            return out
    raise AssertionError(f"connection closed before {kind}")


def test_conformance_transcripts_pass_through_the_binding():
    reports = run_conformance(CONFORMANCE)
    assert len(reports) >= 5
    failed = [r for r in reports if not r["ok"]]
    assert not failed, failed


def test_echo_turn_streams_a_reply():
    agent = sf.Agent("echo", sf.models.echo(delay_ms=1))
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                assert "text.control" in conn.features
                conn.send_text("hello there")
                assert await conn.reply() == "hello there"

        run(main())


def test_tool_round_trip_with_context_and_schema():
    model = sf.models.fake(
        [
            [
                {
                    "kind": "tool_call",
                    "name": "lookup_recipe",
                    "arguments": {"dish": "pancakes", "servings": 2},
                }
            ],
            [{"kind": "text", "text": "Recipe: {tool}"}],
        ]
    )
    agent = sf.Agent("cook", model)
    seen = {}

    @agent.tool
    async def lookup_recipe(ctx: sf.Context, dish: str, servings: int = 1) -> dict:
        """Find a recipe."""
        seen["session"] = ctx.session_id
        return {"dish": dish, "servings": servings}

    tool = agent._tools["lookup_recipe"]
    assert tool.description == "Find a recipe."
    assert tool.parameters["required"] == ["dish"]
    assert tool.parameters["properties"]["servings"] == {"type": "integer"}

    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_text("pancakes please")
                reply = await conn.reply()
                assert reply == 'Recipe: {"dish":"pancakes","servings":2}'
                assert seen["session"] == conn.session_id

        run(main())


def test_write_tools_are_refused_until_durable_actions_exist():
    agent = sf.Agent("x", sf.models.echo())
    with pytest.raises(NotImplementedError):
        agent.tool(effect="write")


def test_schema_from_type_hints():
    def f(a: str, b: list[int], c: Literal["x", "y"], d: float | None = None) -> None: ...

    s = parameters_schema(f, 0)
    assert s["required"] == ["a", "b", "c"]
    assert s["properties"]["b"] == {"type": "array", "items": {"type": "integer"}}
    assert s["properties"]["c"] == {"enum": ["x", "y"]}
    assert s["properties"]["d"] == {"type": "number"}


def build_perception_agent(slow_task_s: float) -> sf.Agent:
    agent = sf.Agent("vision", sf.models.echo())

    async def identify(ctx: sf.TaskContext, object: str) -> None:
        await asyncio.sleep(slow_task_s)
        ctx.commit("scene.identified", f"a {object}")

    @agent.on("obs.camera")
    async def on_camera(ctx: sf.Context, change: sf.Change) -> None:
        ctx.spawn(
            identify,
            reads=[change.key],
            survives="interrupt",
            deadline=5,
            object=change.observation["object"],
        )

    return agent


def test_perception_task_commits_only_when_its_read_is_current():
    agent = build_perception_agent(0.3)
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_json({"object": "mug"}, track="camera")
                frames = await frames_until(
                    conn, "task.status", match=lambda f: f["payload"]["state"] == "accepted"
                )
                assert frames[-1]["payload"]["name"].endswith("identify")

                # A newer frame while the task runs makes its result obsolete.
                conn.send_json({"object": "bowl"}, track="camera")
                await frames_until(
                    conn, "task.status", match=lambda f: f["payload"]["state"] == "running"
                )
                conn.send_json({"object": "plate"}, track="camera")
                frames = await frames_until(
                    conn, "task.status", match=lambda f: f["payload"]["state"] == "accepted"
                )
                states = [f["payload"]["state"] for f in frames if f["type"] == "task.status"]
                assert "obsolete" in states

        run(main())


def test_unsupported_required_feature_is_refused():
    agent = sf.Agent("x", sf.models.echo())
    with serve_in_thread(agent) as url:

        async def main():
            with pytest.raises(RuntimeRefused) as e:
                await connect_agent(url, required=["audio.duplex"])
            assert e.value.code == "unsupported_required_feature"

        run(main())


def test_interrupt_stays_fast_while_a_handler_holds_the_gil():
    """A Python handler that blocks its loop and holds the GIL for 2 s must not delay an
    interrupt: the kernel runs on tokio and never waits for Python."""
    agent = sf.Agent("busy", sf.models.echo(delay_ms=50))
    hog: dict[str, float] = {}

    @agent.on("obs.camera")
    async def hog_gil(ctx: sf.Context, change: sf.Change) -> None:
        hog["start"] = time.monotonic()
        while time.monotonic() < hog["start"] + 2.0:  # CPU-bound: holds the GIL, blocks the loop
            pass
        hog["end"] = time.monotonic()

    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_json({"object": "anything"}, track="camera")
                await asyncio.sleep(0.2)  # the hog is now running
                conn.send_text("one two three four five six seven eight nine ten")
                await frames_until(conn, "output.delta")
                started = time.monotonic()
                command = conn.interrupt()
                frames = await frames_until(
                    conn, "command.ack", match=lambda f: f["payload"]["command_id"] == command
                )
                latency = time.monotonic() - started
                assert "start" in hog and "end" not in hog, (
                    "the hog was not running during the interrupt"
                )
                assert any(f["type"] == "output.invalidated" for f in frames)
                assert latency < 0.25, f"interrupt took {latency:.3f}s while the GIL was held"
                return latency

        latency = run(main())
        print(f"interrupt latency with a GIL-holding handler: {latency * 1000:.1f} ms")
