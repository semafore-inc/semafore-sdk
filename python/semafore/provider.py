"""Write a chat, speech or transcription provider in Python.

Subclass :class:`ChatProvider`, :class:`SpeechProvider` or :class:`Transcriber` and pass an
instance to :func:`semafore.models.from_provider` (or straight to ``Agent(transcriber=...)``).
The runtime drives Python providers exactly like its Rust ones: replies stream as they are
produced, and an interrupt cancels the provider's task at once.

The long-tail providers in :mod:`semafore.providers` (Anthropic, Deepgram, ElevenLabs,
Cartesia) are built this way.
"""

from __future__ import annotations

import abc
import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from . import _native

if TYPE_CHECKING:
    from .agent import Utterance

__all__ = [
    "ChatProvider",
    "ChatRequest",
    "ImageInput",
    "Message",
    "ProviderContext",
    "SpeechProvider",
    "ToolCall",
    "Transcriber",
]

Role = Literal["system", "user", "assistant", "tool"]

_log = logging.getLogger("semafore.provider")


@dataclass(frozen=True)
class ToolCall:
    """A tool call the model made. ``arguments`` is a JSON object as text."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ImageInput:
    """A camera still shown with a user message (only to providers with ``vision``)."""

    media_type: str
    data: bytes


@dataclass(frozen=True)
class Message:
    """One chat message. ``tool`` messages answer the call named by ``tool_call_id``."""

    role: Role
    content: str = ""
    images: tuple[ImageInput, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None


@dataclass(frozen=True)
class ProviderContext:
    """Native session attribution, never a grant or model prompt content."""

    session_id: str
    generation: int | None = None
    output_id: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> ProviderContext | None:
        """Parses optional native attribution from a binding request."""
        if value is None:
            return None
        return cls(value["session_id"], value.get("generation"), value.get("output_id"))


@dataclass(frozen=True)
class ChatRequest:
    """What the runtime asks a chat provider for: the rendered conversation and tools.

    ``tools`` are ``{"name", "description", "parameters"}`` with a JSON Schema each.
    """

    messages: tuple[Message, ...]
    tools: tuple[Mapping[str, Any], ...] = ()
    max_tokens: int | None = None
    temperature: float | None = None
    context: ProviderContext | None = None

    @classmethod
    def from_json(cls, raw: str) -> ChatRequest:
        """Parses the runtime's request."""
        v = json.loads(raw)
        return cls(
            messages=tuple(_message(m) for m in v.get("messages") or ()),
            tools=tuple(v.get("tools") or ()),
            max_tokens=v.get("max_tokens"),
            temperature=v.get("temperature"),
            context=ProviderContext.from_mapping(v.get("context")),
        )


def _message(m: Mapping[str, Any]) -> Message:
    return Message(
        role=m["role"],
        content=m.get("content") or "",
        images=tuple(
            ImageInput(i["media_type"], base64.b64decode(i["data"])) for i in m.get("images") or ()
        ),
        tool_calls=tuple(
            ToolCall(c["id"], c["name"], c.get("arguments") or "{}")
            for c in m.get("tool_calls") or ()
        ),
        tool_call_id=m.get("tool_call_id"),
    )


class ChatProvider(abc.ABC):
    """A streaming chat model written in Python.

    Set ``tool_calls`` and ``vision`` to what the model can do; the runtime never infers them.
    """

    name: str = "python-chat"
    tool_calls: bool = False
    vision: bool = False

    @abc.abstractmethod
    def stream(self, request: ChatRequest) -> AsyncIterator[str | ToolCall]:
        """Yields reply text as it arrives, and each complete tool call.

        Raise to fail the reply. The task is cancelled when the reply is interrupted.
        """


class SpeechProvider:
    """A streaming text-to-speech model written in Python. Audio is mono 16-bit."""

    name: str = "python-speech"
    sample_rate: int = 24_000

    def synthesize(self, text: str, voice: str | None) -> AsyncIterator[bytes]:
        """Yields ``s16le`` PCM at ``sample_rate`` in pieces of any size.

        ``voice`` is the session's voice, or ``None`` for the provider's default.
        """
        raise NotImplementedError("override synthesize or synthesize_with_context")

    def synthesize_with_context(
        self, text: str, voice: str | None, context: ProviderContext | None
    ) -> AsyncIterator[bytes]:
        """Contextual synthesis; existing providers continue through ``synthesize``.

        Native responsive output supplies session/generation/output identity. Standalone
        calls may supply ``None``. This context never authorizes access to another session.
        """
        return self.synthesize(text, voice)


class Transcriber(abc.ABC):
    """Speech to text for ``Agent(transcriber=...)``."""

    @abc.abstractmethod
    async def transcribe(self, utterance: Utterance) -> str | None:
        """The utterance's text, or ``None`` (or blank) to ignore it."""


# ---- adapters the runtime calls ------------------------------------------------------------


class _ChatAdapter:
    def __init__(self, provider: ChatProvider) -> None:
        self.provider = provider

    async def _stream(self, request_json: str, sink: _native.Sink) -> None:
        async with _client_safe(self.provider.name):
            await self._run(request_json, sink)

    async def _run(self, request_json: str, sink: _native.Sink) -> None:
        request = ChatRequest.from_json(request_json)
        stream = self.provider.stream(request)
        try:
            async for item in stream:
                if isinstance(item, ToolCall):
                    more = sink.tool_call(item.id, item.name, item.arguments)
                elif isinstance(item, str):
                    more = sink.text(item)
                else:
                    raise TypeError(f"chat providers yield str or ToolCall, not {type(item)!r}")
                if not more:
                    return
        finally:
            await _aclose(stream)


class _SpeechAdapter:
    def __init__(self, provider: SpeechProvider) -> None:
        self.provider = provider

    async def _synthesize(self, request_json: str, sink: _native.Sink) -> None:
        async with _client_safe(self.provider.name):
            await self._run(request_json, sink)

    async def _run(self, request_json: str, sink: _native.Sink) -> None:
        request = json.loads(request_json)
        stream = self.provider.synthesize_with_context(
            request["text"],
            request.get("voice"),
            ProviderContext.from_mapping(request.get("context")),
        )
        carry = b""
        try:
            async for piece in stream:
                data = carry + bytes(piece)
                cut = len(data) - len(data) % 2
                carry = data[cut:]
                if not sink.audio(data[:cut]):
                    return
        finally:
            await _aclose(stream)


class ProviderFailed(RuntimeError):
    """A provider failed; the message is safe to show clients (details are logged)."""


class _client_safe:
    """Logs a provider's failure in full and re-raises it with a client-safe message.

    The runtime sends a failed reply's reason to the client, so provider response bodies
    stay in the server log: clients see ``client_message`` (an HTTP status) or the error type.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, _tb: object
    ) -> bool:
        if error is None or not isinstance(error, Exception) or isinstance(error, ProviderFailed):
            return False
        _log.error("provider %s failed", self.name, exc_info=error)
        status = getattr(error, "status_code", None)
        message = getattr(error, "client_message", None) or (
            f"{self.name} returned HTTP {status}"
            if isinstance(status, int)
            else f"{self.name} failed ({type(error).__name__})"
        )
        raise ProviderFailed(message) from error


async def _aclose(stream: object) -> None:
    close = getattr(stream, "aclose", None)
    if close is not None:
        await close()


def bind_chat(provider: ChatProvider, loop: asyncio.AbstractEventLoop) -> _native.Model:
    """The native model that runs ``provider`` on ``loop``."""
    return _native.Model.python(
        _ChatAdapter(provider), loop, provider.name, provider.tool_calls, provider.vision
    )


def bind_speech(provider: SpeechProvider, loop: asyncio.AbstractEventLoop) -> _native.Speech:
    """The native speech model that runs ``provider`` on ``loop``."""
    return _native.Speech.python(
        _SpeechAdapter(provider), loop, provider.name, provider.sample_rate
    )


async def complete(
    provider: ChatProvider,
    messages: Iterable[Mapping[str, Any]],
    max_tokens: int | None,
    context: ProviderContext | None = None,
) -> str:
    """The full reply of a Python chat provider, for ``Model.complete``."""
    request = ChatRequest(
        messages=tuple(Message(role=m["role"], content=m.get("content") or "") for m in messages),
        max_tokens=max_tokens,
        context=context,
    )
    parts: list[str] = []
    stream = provider.stream(request)
    try:
        async for item in stream:
            if isinstance(item, str):
                parts.append(item)
    finally:
        await _aclose(stream)
    return "".join(parts)
