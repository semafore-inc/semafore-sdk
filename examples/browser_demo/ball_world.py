"""A tiny offline world model for the browser demo: a ball the viewer steers.

It stands in for a real interactive world model (which needs a GPU) so the page exercises the
whole ``world.stream`` path: frames at a fixed rate, latest-wins actions, reset with a seed,
pause and resume, and episode fencing. Frames are raw ``rgb24`` drawn in pure Python.
"""

from __future__ import annotations

import random
from typing import Any, ClassVar

import semafore as sf

WIDTH, HEIGHT, FPS = 160, 120, 15
RADIUS = 7
SPEED = 3.0


def clamp(v: float, lo: float, hi: float) -> float:
    """Keeps ``v`` within ``[lo, hi]``."""
    return max(lo, min(hi, v))


def steer(value: object) -> tuple[float, float]:
    """Reads an action ``{"dx": -1..1, "dy": -1..1}``; anything else means stand still."""
    if not isinstance(value, dict):
        return 0.0, 0.0
    dx, dy = value.get("dx", 0), value.get("dy", 0)
    if not isinstance(dx, int | float) or not isinstance(dy, int | float):
        return 0.0, 0.0
    return clamp(float(dx), -1, 1), clamp(float(dy), -1, 1)


def background(seed: int | None, episode: int) -> bytes:
    """A muted colour that changes with each episode (and its seed, when given)."""
    rng = random.Random(seed if seed is not None else episode)
    return bytes(rng.randrange(30, 110) for _ in range(3))


def render(bg: bytes, x: float, y: float, frame: int) -> bytes:
    """One ``rgb24`` frame: the background, a frame counter bar and the ball at ``(x, y)``."""
    img = bytearray(bg * (WIDTH * HEIGHT))
    # A bar that sweeps along the top edge shows the stream is live (and when it pauses).
    bar = frame % WIDTH
    img[bar * 3 : (bar + 1) * 3] = b"\xff\xff\xff"
    cx, cy = round(x), round(y)
    for row in range(max(0, cy - RADIUS), min(HEIGHT, cy + RADIUS + 1)):
        half = int((RADIUS**2 - (row - cy) ** 2) ** 0.5)
        left, right = max(0, cx - half), min(WIDTH - 1, cx + half)
        start = (row * WIDTH + left) * 3
        img[start : start + (right - left + 1) * 3] = b"\xf5\xc4\x2b" * (right - left + 1)
    return bytes(img)


class BallWorld(sf.worlds.WorldProvider):
    """Arrow keys move the ball; reset starts a new episode in a new colour."""

    name = "ball"
    codec = "rgb24"
    width, height, fps = WIDTH, HEIGHT, FPS
    text_prompt = False
    action_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "dx": {"type": "number", "minimum": -1, "maximum": 1},
            "dy": {"type": "number", "minimum": -1, "maximum": 1},
        },
    }

    async def run(self, stream: sf.worlds.WorldStream) -> None:
        """Moves the ball by the newest action each frame until the session ends."""
        episode, frame = 0, 0
        x, y, bg = WIDTH / 2, HEIGHT / 2, b""
        while await stream.tick():
            if stream.episode != episode:
                episode, frame = stream.episode, 0
                x, y, bg = WIDTH / 2, HEIGHT / 2, background(stream.seed, episode)
            action = stream.action
            dx, dy = steer(action.value if action is not None else None)
            x = clamp(x + dx * SPEED, RADIUS, WIDTH - 1 - RADIUS)
            y = clamp(y + dy * SPEED, RADIUS, HEIGHT - 1 - RADIUS)
            frame += 1
            if not stream.send(render(bg, x, y, frame)):
                return
