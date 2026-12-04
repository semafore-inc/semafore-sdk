"""semafore.testing.simulate: one session on the kernel's virtual clock (Plan 30 S1)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
import semafore as sf
from semafore.testing import simulate


def _frame(kind: str, payload: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "v": "1.0",
        "type": kind,
        "session_id": "sess_1",
        "attachment_epoch": 1,
        "payload": payload,
        **extra,
    }


def say(at_ms: int, text: str, seq: int = 1) -> dict[str, Any]:
    data = {"kind": "text", "text": text}
    payload = {"track_id": "user", "track_seq": seq, "captured_at": at_ms, "data": data}
    return {"at_ms": at_ms, "event": "client", "frame": _frame("observation.submit", payload)}


def camera(at_ms: int, value: Any, seq: int) -> dict[str, Any]:
    data = {"kind": "json", "value": value}
    payload = {"track_id": "camera", "track_seq": seq, "captured_at": at_ms, "data": data}
    return {"at_ms": at_ms, "event": "client", "frame": _frame("observation.submit", payload)}


def interrupt(at_ms: int, generation: int) -> dict[str, Any]:
    frame = _frame(
        "interaction.interrupt",
        {"generation": generation},
        command_window="cw_1",
        command_id="cmd_1",
    )
    return {"at_ms": at_ms, "event": "client", "frame": frame}


def kinds(frames: list[dict[str, Any]]) -> list[tuple[int, str]]:
    return [(f["at_ms"], f["frame"]["type"]) for f in frames]


def test_virtual_minutes_run_instantly_and_repeat_exactly():
    agent = sf.Agent("echo", sf.models.echo(delay_ms=20_000))
    steps = [say(10, "one two three")]
    started = time.monotonic()
    first = simulate(agent, steps, until_ms=120_000)
    assert time.monotonic() - started < 5
    deltas = [
        (f["at_ms"], f["frame"]["payload"]["text"])
        for f in first
        if f["frame"]["type"] == "output.delta"
    ]
    assert deltas == [(20_010, "one "), (40_010, "two "), (60_010, "three")]
    assert (60_010, "output.completed") in kinds(first)
    assert simulate(agent, steps, until_ms=120_000) == first


def test_python_sleep_and_loop_time_follow_the_kernel_clock():
    agent = sf.Agent("vision", sf.models.echo())
    seen: list[float] = []

    async def identify(ctx: sf.TaskContext) -> None:
        loop = asyncio.get_running_loop()
        seen.append(loop.time())
        await asyncio.sleep(30)
        seen.append(loop.time())
        ctx.commit("scene", {"thing": "cup"})

    @agent.on("obs.camera")
    async def on_camera(ctx: sf.Context, change: sf.Change) -> None:
        if change.version == 1:
            ctx.spawn(identify, reads=["obs.camera"], survives="interrupt")

    accepted = simulate(agent, [camera(100, {"object": "cup"}, 1)], until_ms=40_000)
    assert seen == [pytest.approx(0.1), pytest.approx(30.1)]
    states = [
        (f["at_ms"], f["frame"]["payload"]["state"])
        for f in accepted
        if f["frame"]["type"] == "task.status"
    ]
    assert states == [(100, "queued"), (100, "running"), (30_100, "accepted")]

    # A newer frame while the task sleeps fences its result at commit time.
    seen.clear()
    fenced = simulate(
        agent,
        [camera(100, {"object": "cup"}, 1), camera(10_000, {"object": "mug"}, 2)],
        until_ms=40_000,
    )
    final = [f for f in fenced if f["frame"]["type"] == "task.status"][-1]
    assert final["frame"]["payload"]["state"] == "obsolete"
    assert final["at_ms"] in (10_000, 30_100)


def test_real_cpu_time_in_a_handler_does_not_advance_virtual_time():
    agent = sf.Agent("busy", sf.models.echo())
    seen: list[float] = []

    @agent.on("obs.camera")
    async def on_camera(ctx: sf.Context, change: sf.Change) -> None:
        loop = asyncio.get_running_loop()
        seen.append(loop.time())
        # Blocks the loop for real time on purpose; the session ticks every 50 ms meanwhile.
        time.sleep(0.3)  # noqa: ASYNC251
        seen.append(loop.time())
        await asyncio.sleep(0)
        seen.append(loop.time())

    frames = simulate(agent, [camera(500, {"object": "cup"}, 1)], until_ms=1_000)
    assert seen == [0.5, 0.5, 0.5]
    assert frames[0]["frame"]["type"] == "runtime.welcome"


def test_interrupt_at_a_virtual_time_invalidates_the_reply():
    agent = sf.Agent("echo", sf.models.echo(delay_ms=1_000))
    frames = simulate(agent, [say(0, "a b c d e"), interrupt(2_500, 1)], until_ms=10_000)
    assert (2_500, "output.invalidated") in kinds(frames)
    late = [f for f in frames if f["frame"]["type"] == "output.delta" and f["at_ms"] > 2_500]
    assert late == []
    assert [
        f["frame"]["payload"]["text"] for f in frames if f["frame"]["type"] == "output.delta"
    ] == ["a ", "b "]


def test_steps_after_the_end_are_refused():
    agent = sf.Agent("echo", sf.models.echo())
    with pytest.raises(ValueError, match="after until_ms"):
        simulate(agent, [say(5_000, "late")], until_ms=1_000)


def test_handlers_still_running_at_the_end_are_cancelled_and_clean_up():
    agent = sf.Agent("slow", sf.models.echo())
    events: list[str] = []

    @agent.on("obs.camera")
    async def on_camera(ctx: sf.Context, change: sf.Change) -> None:
        try:
            await asyncio.sleep(3_600)
            events.append("finished")
        except asyncio.CancelledError:
            events.append("cancelled")
            raise
        finally:
            await asyncio.sleep(0.01)  # cleanup that awaits, after the clock is real again
            events.append("cleaned")

    started = time.monotonic()
    simulate(agent, [camera(10, {"object": "cup"}, 1)], until_ms=1_000)
    assert time.monotonic() - started < 5
    assert events == ["cancelled", "cleaned"]
