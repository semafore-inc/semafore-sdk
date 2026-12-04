"""Client for a Semafore agent over WebSocket (Plan 29 text-control profile)."""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import AsyncIterator, Iterable, Mapping
from typing import Any

from . import _native

__all__ = ["AgentConnection", "RuntimeRefused", "connect_agent"]


class RuntimeRefused(RuntimeError):
    """The runtime refused the session (for example, an unsupported required feature)."""

    def __init__(self, error: Mapping[str, Any]) -> None:
        """Keeps the runtime's error payload."""
        super().__init__(f"{error.get('code')}: {error.get('message')}")
        self.code = error.get("code")
        self.error = dict(error)


class AgentConnection:
    """One attached session. Use :func:`connect_agent` to open it."""

    def __init__(self, client: _native.Client, welcome: dict[str, Any]) -> None:
        """Wraps a negotiated client; use `connect_agent`."""
        self._client = client
        self.welcome = welcome
        payload = welcome["payload"]
        self.session_id: str = welcome["session_id"]
        self.attachment_epoch: int = welcome["attachment_epoch"]
        self.features: list[str] = payload.get("features", [])
        self.limits: dict[str, Any] = payload.get("limits", {})
        self.command_window: str = payload["command_window"]["id"]
        self.generation = 0
        self._track_seq: dict[str, int] = {}
        self._commands = itertools.count(1)
        self._started = time.monotonic()

    # ---- sending -------------------------------------------------------------------------

    def _frame(self, kind: str, payload: dict[str, Any], command_id: str | None = None) -> None:
        frame: dict[str, Any] = {
            "v": _native.PROTOCOL_VERSION,
            "type": kind,
            "session_id": self.session_id,
            "attachment_epoch": self.attachment_epoch,
            "payload": payload,
        }
        if command_id is not None:
            frame["command_window"] = self.command_window
            frame["command_id"] = command_id
        self._client.send(json.dumps(frame))

    def _observe(self, track: str, data: dict[str, Any]) -> None:
        seq = self._track_seq.get(track, 0) + 1
        self._track_seq[track] = seq
        captured_at = int((time.monotonic() - self._started) * 1000)
        self._frame(
            "observation.submit",
            {"track_id": track, "track_seq": seq, "captured_at": captured_at, "data": data},
        )

    def send_text(self, text: str, *, track: str = "user") -> None:
        """Sends a user turn."""
        self._observe(track, {"kind": "text", "text": text})

    def send_json(self, value: Any, *, track: str) -> None:
        """Sends a structured observation, such as a camera sample's detections."""
        self._observe(track, {"kind": "json", "value": value})

    def interrupt(self, generation: int | None = None) -> str:
        """Interrupts the current output. Returns the command ID echoed in ``command.ack``."""
        command_id = f"cmd_{next(self._commands)}"
        gen = self.generation if generation is None else generation
        self._frame("interaction.interrupt", {"generation": gen}, command_id)
        return command_id

    def cancel_task(self, task_id: str) -> str:
        """Asks the runtime to cancel a task. Returns the command ID."""
        command_id = f"cmd_{next(self._commands)}"
        self._frame("task.cancel", {"task_id": task_id}, command_id)
        return command_id

    # ---- receiving -----------------------------------------------------------------------

    async def recv(self) -> dict[str, Any] | None:
        """The next frame, or ``None`` when the connection has closed."""
        raw = await self._client.recv()
        if raw is None:
            return None
        frame = json.loads(raw)
        payload = frame.get("payload", {})
        if frame.get("type") == "output.delta":
            self.generation = max(self.generation, payload.get("generation", 0))
        elif frame.get("type") == "output.invalidated":
            self.generation = max(self.generation, payload.get("next_generation", 0))
        return frame

    async def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        """Yields frames until the connection closes."""
        while (frame := await self.recv()) is not None:
            yield frame

    async def reply(self) -> str:
        """Collects ``output.delta`` text until the output completes or is invalidated."""
        text = []
        async for frame in self:
            kind = frame["type"]
            if kind == "output.delta":
                text.append(frame["payload"]["text"])
            elif kind in ("output.completed", "output.invalidated"):
                break
            elif kind == "runtime.error":
                raise RuntimeRefused(frame["payload"])
        return "".join(text)

    def close(self) -> None:
        """Closes the connection."""
        self._client.close()

    async def __aenter__(self) -> AgentConnection:
        """Returns the connection."""
        return self

    async def __aexit__(self, *_: object) -> None:
        """Closes the connection."""
        self.close()


async def connect_agent(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    required: Iterable[str] = ("text.control",),
    optional: Iterable[str] = ("task.status",),
) -> AgentConnection:
    """Connects, negotiates with ``runtime.hello`` and returns the attached session.

    On Semafore, pass the grant in ``headers`` (``{"Authorization": "Bearer ..."}``).
    """
    client = await _native.Client.connect(url, list((headers or {}).items()))
    hello = {
        "v": _native.PROTOCOL_VERSION,
        "type": "runtime.hello",
        "payload": {
            "versions": [_native.PROTOCOL_VERSION],
            "required": list(required),
            "optional": list(optional),
        },
    }
    client.send(json.dumps(hello))
    raw = await client.recv()
    if raw is None:
        raise ConnectionError("the runtime closed the connection during negotiation")
    frame = json.loads(raw)
    if frame.get("type") == "runtime.error":
        client.close()
        raise RuntimeRefused(frame["payload"])
    if frame.get("type") != "runtime.welcome":
        client.close()
        raise ConnectionError(f"expected runtime.welcome, got {frame.get('type')}")
    return AgentConnection(client, frame)
