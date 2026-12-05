"""Camera stills (``video.input``) through the Python binding and client."""

from __future__ import annotations

import asyncio

import semafore as sf
from semafore.client import connect_agent
from semafore.testing import serve_in_thread


def _jpeg(size: int, fill: int) -> bytes:
    """Bytes that pass the runtime's JPEG signature check; it never decodes images."""
    return b"\xff\xd8\xff\xe0" + bytes([fill]) * (size - 6) + b"\xff\xd9"


async def _until(conn, kind: str, match=lambda f: True) -> list[dict]:
    frames = []
    while True:
        frame = await asyncio.wait_for(conn.recv(), 10)
        assert frame is not None, "connection closed"
        frames.append(frame)
        if frame["type"] == "runtime.error":
            raise AssertionError(frame)
        if frame["type"] == kind and match(frame):
            return frames


def test_stills_reach_handlers_and_a_vision_model():
    agent = sf.Agent("eyes", sf.models.fake([[{"kind": "images"}]], vision=True))
    seen: list[tuple[object, sf.Image | None]] = []

    @agent.on("obs.camera")
    async def look(ctx: sf.Context, change: sf.Change) -> None:
        seen.append((change.observation, ctx.image("camera")))
        ctx.commit("camera.looked", change.value["track_seq"])

    image = _jpeg(40_000, 0x42)
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, required=("text.control", "video.input")) as conn:
                assert conn.limits["max_image_bytes"] == 256 * 1024
                camera = conn.open_camera("camera")
                acked = await _until(conn, "command.ack")
                assert acked[-1]["payload"]["result"]["status"] == "opened"
                camera.send_image(image, captured_at_ms=1_000)
                for _ in range(200):
                    if seen:
                        break
                    await asyncio.sleep(0.01)
                conn.send_text("what do you see?")
                frames = await _until(conn, "output.completed")
                reply = "".join(f["payload"]["text"] for f in frames if f["type"] == "output.delta")
                assert reply == "1 image: image/jpeg 40000 bytes"
                try:
                    camera.send_image(b"x" * (300 * 1024))
                except ValueError as e:
                    assert "max_image_bytes" in str(e)
                else:
                    raise AssertionError("oversized still was sent")

        asyncio.run(main())
    assert len(seen) == 1
    observation, still = seen[0]
    assert observation == {"kind": "image", "codec": "jpeg", "bytes": 40_000}
    assert still is not None
    assert (still.track_id, still.seq, still.captured_at_ms) == ("camera", 1, 1_000)
    assert still.media_type == "image/jpeg" and still.data == image


def test_camera_refused_without_video_input():
    agent = sf.Agent("blind", sf.models.echo())
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.open_camera("camera", codec="png")
                frames = []
                while not any(f["type"] == "command.ack" for f in frames):
                    frames.append(await asyncio.wait_for(conn.recv(), 10))
                error = next(f for f in frames if f["type"] == "runtime.error")
                assert error["payload"]["code"] == "invalid_track"
                assert error["payload"]["message"] == "video.input was not negotiated"

        asyncio.run(main())
