"""World models: interactive generated streams a client steers while it watches.

Give one to ``Agent(world=...)``. Clients that negotiate ``world.stream`` receive its frames
(binary world frames, in the format announced in ``runtime.welcome``) and steer it with
``world.action`` (the newest action wins) and ``world.control`` (reset, pause, resume). The
runtime owns episodes and pausing and never lets the stream wait for a slow client: frames it
cannot send at once are dropped, and frame sequence gaps show it.

Write your own by subclassing :class:`WorldProvider`::

    class Doodle(sf.worlds.WorldProvider):
        name = "doodle"
        codec = "jpeg"
        width, height, fps = 320, 240, 15

        async def run(self, stream: sf.worlds.WorldStream) -> None:
            while await stream.tick():
                stream.send(render(stream.episode, stream.action))
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from . import _native

__all__ = ["World", "WorldInput", "WorldProvider", "WorldStream", "fake"]

Codec = Literal["jpeg", "png", "webp", "rgb24"]


@dataclass(frozen=True)
class WorldInput:
    """A client's control input: its ``action_seq`` and JSON ``value``."""

    seq: int
    value: Any


class WorldStream:
    """The session's end of a world: read the inputs, send frames. Nothing here blocks."""

    def __init__(self, native: _native.WorldStream, fps: int) -> None:
        """Wraps the native stream; the runtime creates it."""
        self._native = native
        self._period = 1.0 / fps
        self._next = time.monotonic()

    @property
    def episode(self) -> int:
        """The current episode, from 1; a client's reset starts the next."""
        return int(self._native.episode)

    @property
    def prompt(self) -> str | None:
        """The text prompt the current episode started from."""
        return self._native.setup[0]

    @property
    def seed(self) -> int | None:
        """The seed the current episode started from."""
        return self._native.setup[1]

    @property
    def paused(self) -> bool:
        """Whether the client paused the stream."""
        return bool(self._native.paused)

    @property
    def closed(self) -> bool:
        """Whether the session has ended; return from ``run`` when it has."""
        return bool(self._native.closed)

    @property
    def action(self) -> WorldInput | None:
        """The newest action, or ``None`` before the first. Older ones are never seen."""
        raw = self._native.action
        return None if raw is None else WorldInput(raw[0], json.loads(raw[1]))

    def send(
        self, frame: bytes, *, action_seq: int | None = None, pts_ms: int | None = None
    ) -> bool:
        """Sends one frame of the current episode in the declared codec.

        ``action_seq`` is the action the frame reflects (default: the newest); ``pts_ms`` its
        model time (default: time since the episode began). Returns ``False`` once the session
        has ended. A frame the runtime cannot take at once is dropped.
        """
        return bool(self._native.frame(frame, action_seq, pts_ms))

    def fail(self, reason: str) -> None:
        """Reports that this episode failed; the client may reset to start another."""
        self._native.fail(reason)

    async def tick(self) -> bool:
        """Waits for the next frame time at the declared fps, and while paused.

        Returns ``False`` once the session has ended, so ``while await stream.tick():`` runs
        the generation loop for exactly the life of the session.
        """
        while not self.closed:
            now = time.monotonic()
            if self.paused:
                self._next = now + self._period
                await asyncio.sleep(self._period)
                continue
            if self._next > now:
                await asyncio.sleep(self._next - now)
            # Never catch up on missed ticks: a late frame is better than a burst.
            self._next = max(self._next + self._period, time.monotonic())
            return not self.closed
        return False


class WorldProvider:
    """A world model written in Python; subclass it and implement :meth:`run`.

    Set the class attributes to describe the stream. ``can_pause`` means pausing stops
    generation (otherwise the runtime only stops delivery); ``action_schema`` documents the
    ``value`` of an action for clients.
    """

    name: ClassVar[str] = "python-world"
    codec: ClassVar[Codec] = "jpeg"
    width: ClassVar[int] = 640
    height: ClassVar[int] = 360
    fps: ClassVar[int] = 15
    can_reset: ClassVar[bool] = True
    can_pause: ClassVar[bool] = True
    text_prompt: ClassVar[bool] = True
    action_schema: ClassVar[dict[str, Any]] = {}

    async def run(self, stream: WorldStream) -> None:
        """Generates frames for one session until ``stream.closed``.

        Read ``stream.episode`` each frame: a change means the client reset, and the new
        episode's ``prompt`` and ``seed`` apply. Returning or raising closes the world for the
        rest of the session.
        """
        raise NotImplementedError

    async def _run(self, native: _native.WorldStream) -> str:
        await self.run(WorldStream(native, self.fps))
        return json.dumps(None)


class World:
    """A world model for ``Agent(world=...)``: :func:`fake`, or a :class:`WorldProvider`."""

    def __init__(self, source: _native.World | WorldProvider) -> None:
        """Wraps a native world or a Python provider."""
        self._source = source

    @property
    def name(self) -> str:
        """The model's name."""
        if isinstance(self._source, WorldProvider):
            return self._source.name
        return str(self._source.name)

    def _bind(self, loop: asyncio.AbstractEventLoop) -> _native.World:
        p = self._source
        if not isinstance(p, WorldProvider):
            return p
        return _native.World.python(
            p,
            loop,
            p.name,
            p.codec,
            p.width,
            p.height,
            p.fps,
            p.can_reset,
            p.can_pause,
            p.text_prompt,
            json.dumps(p.action_schema),
        )

    def __repr__(self) -> str:
        """Shows the model name."""
        return f"World({self.name!r})"


def fake(fps: int = 10) -> World:
    """A deterministic world for tests: each frame is one RGB pixel ``[episode, seq, action]``."""
    return World(_native.World.fake(fps))
