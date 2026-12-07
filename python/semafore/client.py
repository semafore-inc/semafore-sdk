"""Client for a Semafore agent over WebSocket (Plan 29 text-control profile)."""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import AsyncIterator, Iterable, Mapping
from typing import Any

from . import _native

__all__ = ["AgentConnection", "AudioTrack", "CameraTrack", "RuntimeRefused", "connect_agent"]


class RuntimeRefused(RuntimeError):
    """The runtime refused the session (for example, an unsupported required feature)."""

    def __init__(self, error: Mapping[str, Any]) -> None:
        """Keeps the runtime's error payload."""
        super().__init__(f"{error.get('code')}: {error.get('message')}")
        self.code = error.get("code")
        self.error = dict(error)


class AudioTrack:
    """An open input audio track. Send ``s16le`` PCM in the format it was opened with."""

    def __init__(
        self, conn: AgentConnection, track_id: str, binary_id: int, sample_rate: int, channels: int
    ) -> None:
        """Use :meth:`AgentConnection.open_audio`."""
        self._conn = conn
        self.track_id = track_id
        self.binary_id = binary_id
        self.sample_rate = sample_rate
        self.channels = channels
        self._seq = 0

    def send_pcm(self, pcm: bytes) -> None:
        """Sends one chunk of interleaved signed 16-bit little-endian PCM (20 ms is typical)."""
        if len(pcm) % (2 * self.channels):
            raise ValueError("pcm must hold whole 16-bit sample frames")
        self._seq += 1
        self._conn._client.send_bytes(_native.encode_audio_frame(self.binary_id, self._seq, pcm))

    def close(self) -> str:
        """Closes the track. An utterance in progress is discarded. Returns the command ID."""
        return self._conn._command("track.close", {"track_id": self.track_id})


class CameraTrack:
    """An open camera track (``video.input``). Send one encoded still per call."""

    def __init__(self, conn: AgentConnection, track_id: str, binary_id: int, codec: str) -> None:
        """Use :meth:`AgentConnection.open_camera`."""
        self._conn = conn
        self.track_id = track_id
        self.binary_id = binary_id
        self.codec = codec
        self._seq = 0

    def send_image(self, image: bytes, *, captured_at_ms: int | None = None) -> None:
        """Sends one still in the track's codec.

        The runtime accepts about ``limits["visual_samples_per_second"]`` stills per second
        and drops the rest (reported as an ``overload`` gap), so sample at that rate. A still
        must fit ``limits["max_image_bytes"]`` with its 16-byte header.
        """
        limit = self._conn.limits.get("max_image_bytes")
        if limit is not None and len(image) + 16 > limit:
            raise ValueError(f"image of {len(image)} bytes exceeds max_image_bytes {limit}")
        self._seq += 1
        at = self._conn._elapsed_ms() if captured_at_ms is None else captured_at_ms
        frame = _native.encode_image_frame(self.binary_id, self._seq, at, image)
        self._conn._client.send_bytes(frame)

    def close(self) -> str:
        """Closes the track; its stills are forgotten. Returns the command ID."""
        return self._conn._command("track.close", {"track_id": self.track_id})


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
        #: Format of spoken replies (``binary_id``, ``codec``, ``sample_rate``, ``channels``)
        #: when ``audio.output`` was negotiated, else ``None``.
        self.audio_output: dict[str, Any] | None = payload.get("audio_output")
        #: The world stream (``binary_id``, ``model``, ``codec``, ``width``, ``height``,
        #: ``fps``, ``capabilities``) when ``world.stream`` was negotiated, else ``None``.
        self.world: dict[str, Any] | None = payload.get("world")
        #: The world episode frames must belong to; advanced by ``world.status``.
        self.world_episode = 1
        self._world_actions = itertools.count(1)
        self.generation = 0
        self._track_seq: dict[str, int] = {}
        self._commands = itertools.count(1)
        self._audio: list[AudioTrack] = []
        self._binary_ids = itertools.count(1)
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

    def _elapsed_ms(self) -> int:
        return int((time.monotonic() - self._started) * 1000)

    def _observe(self, track: str, data: dict[str, Any]) -> None:
        seq = self._track_seq.get(track, 0) + 1
        self._track_seq[track] = seq
        captured_at = self._elapsed_ms()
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

    def _command(self, kind: str, payload: dict[str, Any]) -> str:
        command_id = f"cmd_{next(self._commands)}"
        self._frame(kind, payload, command_id)
        return command_id

    def open_audio(
        self, track_id: str = "mic", *, sample_rate: int = 16_000, channels: int = 1
    ) -> AudioTrack:
        """Opens an input audio track (needs ``audio.input``). Then stream with ``send_pcm``.

        The runtime acknowledges with ``command.ack``; a refusal arrives as
        ``runtime.error invalid_track``.
        """
        binary_id = next(self._binary_ids)
        self._command(
            "track.open",
            {
                "track_id": track_id,
                "binary_id": binary_id,
                "codec": "pcm_s16le",
                "sample_rate": sample_rate,
                "channels": channels,
            },
        )
        track = AudioTrack(self, track_id, binary_id, sample_rate, channels)
        self._audio.append(track)
        return track

    def open_camera(self, track_id: str = "camera", *, codec: str = "jpeg") -> CameraTrack:
        """Opens a camera track (needs ``video.input``). Then send stills with ``send_image``.

        ``codec`` is ``jpeg``, ``png`` or ``webp``. The runtime acknowledges with
        ``command.ack``; a refusal arrives as ``runtime.error invalid_track``.
        """
        if codec not in ("jpeg", "png", "webp"):
            raise ValueError(f"codec must be jpeg, png or webp, not {codec!r}")
        binary_id = next(self._binary_ids)
        self._command("track.open", {"track_id": track_id, "binary_id": binary_id, "codec": codec})
        return CameraTrack(self, track_id, binary_id, codec)

    def cancel_task(self, task_id: str) -> str:
        """Asks the runtime to cancel a task. Returns the command ID."""
        command_id = f"cmd_{next(self._commands)}"
        self._frame("task.cancel", {"task_id": task_id}, command_id)
        return command_id

    def replay(self, after_server_seq: int) -> str:
        """Asks for the reliable events after ``after_server_seq`` (after a reattach).

        They arrive with their original ``server_seq``, then a ``command.ack`` whose result
        is ``replayed``. If they are no longer retained the runtime sends ``runtime.error
        replay_unavailable`` and a ``runtime.snapshot`` to resume from instead.
        """
        return self._command("runtime.replay", {"after_server_seq": after_server_seq})

    def decide(self, token: str) -> str:
        """Relays a decision your backend signed (needs ``action.proposal``).

        Returns the command ID; a refusal arrives as ``runtime.error invalid_decision``.
        The client cannot make or alter a decision.
        """
        return self._command("action.decide", {"token": token})

    def world_action(self, value: Any) -> int:
        """Sends a control input to the world model (needs ``world.stream``).

        The model samples the newest action at each frame. Returns its ``action_seq``, which
        the frames that reflect it carry.
        """
        seq = next(self._world_actions)
        self._frame("world.action", {"action_seq": seq, "value": value})
        return seq

    def world_reset(self, *, prompt: str | None = None, seed: int | None = None) -> str:
        """Starts a new world episode; ``world.status`` announces it. Returns the command ID."""
        payload: dict[str, Any] = {"op": "reset"}
        if prompt is not None:
            payload["prompt"] = prompt
        if seed is not None:
            payload["seed"] = seed
        return self._command("world.control", payload)

    def world_pause(self) -> str:
        """Pauses the world stream. Returns the command ID."""
        return self._command("world.control", {"op": "pause"})

    def world_resume(self) -> str:
        """Resumes the world stream. Returns the command ID."""
        return self._command("world.control", {"op": "resume"})

    def ack_played(
        self, output_id: str, generation: int, start: int, end: int, *, confirm: bool = False
    ) -> str | None:
        """Reports chunks ``start..=end`` of an output as played (needs ``playback.ack``).

        Ranges must continue the played prefix. An interrupted reply is kept in the
        agent's history only up to the last acknowledged chunk. With ``confirm=True``
        the ack is a command and the returned ID is echoed in ``command.ack``.
        """
        command_id = f"cmd_{next(self._commands)}" if confirm else None
        payload = {
            "output_id": output_id,
            "generation": generation,
            "chunk_start_seq": start,
            "chunk_end_seq": end,
        }
        self._frame("playback.ack", payload, command_id)
        return command_id

    # ---- receiving -----------------------------------------------------------------------

    async def recv(self) -> dict[str, Any] | None:
        """The next frame, or ``None`` when the connection has closed.

        Spoken output arrives as ``{"type": "output.audio", "payload": {...}}`` with
        ``generation``, ``chunk_seq`` (the ``output.delta`` it speaks), ``last`` (the chunk's
        final frame: acknowledge the chunk with :meth:`ack_played` once it has played),
        ``seq`` and the audio: ``pcm`` (mono ``s16le`` bytes at ``audio_output["sample_rate"]``),
        or ``opus`` (one Opus packet; empty on a final frame without audio) when the session
        negotiated ``audio.opus``. Audio frames are not ordered relative to JSON frames; match
        them by generation and chunk.

        World frames arrive as ``{"type": "world.frame", "payload": {...}}`` with ``episode``,
        ``seq``, ``action_seq`` (or ``None``), ``pts_ms`` and ``data``; frames of an episode
        older than the newest ``world.status`` are skipped.
        """
        while True:
            raw = await self._client.recv()
            if raw is None:
                return None
            if isinstance(raw, bytes) and raw[:1] == b"\x04" and self.world is not None:
                frame = _world_frame(raw)
                if frame["payload"]["episode"] < self.world_episode:
                    continue
                return frame
            break
        if isinstance(raw, bytes):
            codec = (self.audio_output or {}).get("codec", "pcm_s16le")
            return _output_audio(raw, "opus" if codec == "opus" else "pcm")
        frame = json.loads(raw)
        payload = frame.get("payload", {})
        if frame.get("type") == "output.delta":
            self.generation = max(self.generation, payload.get("generation", 0))
        elif frame.get("type") == "output.invalidated":
            self.generation = max(self.generation, payload.get("next_generation", 0))
        elif frame.get("type") == "world.status":
            self.world_episode = max(self.world_episode, payload.get("episode", 1))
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


def _world_frame(raw: bytes) -> dict[str, Any]:
    binary_id, episode, seq, action_seq, pts_ms, data = _native.decode_world_frame(raw)
    return {
        "type": "world.frame",
        "payload": {
            "binary_id": binary_id,
            "episode": episode,
            "seq": seq,
            "action_seq": action_seq,
            "pts_ms": pts_ms,
            "data": data,
        },
    }


def _output_audio(raw: bytes, key: str) -> dict[str, Any]:
    binary_id, seq, generation, chunk_seq, last, audio = _native.decode_output_audio(raw)
    return {
        "type": "output.audio",
        "payload": {
            "binary_id": binary_id,
            "seq": seq,
            "generation": generation,
            "chunk_seq": chunk_seq,
            "last": last,
            key: audio,
        },
    }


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
