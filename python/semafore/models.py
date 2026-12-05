"""Model providers. Each wraps a streaming model implemented in the Rust runtime."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from . import _native

__all__ = ["Model", "Speech", "echo", "fake", "fake_speech", "openai_compatible", "openai_speech"]


class Model:
    """A chat model the runtime can stream from.

    The agent's ``fast`` model answers the user. Any model can also be called directly from
    tasks with :meth:`complete`, for example a larger ``slow`` model doing background work.
    """

    def __init__(self, native: _native.Model) -> None:
        """Wraps a native model."""
        self._native = native

    @property
    def name(self) -> str:
        """The provider's model name."""
        return self._native.name

    async def complete(
        self,
        prompt: str | Iterable[Mapping[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Returns the model's full reply to ``prompt`` (a string or chat messages).

        Cancelling the awaiting task stops the request.
        """
        if isinstance(prompt, str):
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        else:
            messages = [dict(m) for m in prompt]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        return await self._native.complete(json.dumps(messages), max_tokens)

    def __repr__(self) -> str:
        """Shows the model name."""
        return f"Model({self.name!r})"


def openai_compatible(
    model: str,
    base_url: str = "https://api.openai.com/v1",
    *,
    api_key_env: str | None = "OPENAI_API_KEY",
) -> Model:
    """An OpenAI-compatible chat endpoint: OpenAI, vLLM, or vLLM served on Semafore.

    The API key is read from the ``api_key_env`` environment variable by the runtime and is
    never held by Python. Pass ``api_key_env=None`` for endpoints without a key.
    """
    return Model(_native.Model.openai_compatible(model, base_url, api_key_env))


class Speech:
    """A text-to-speech model. Give one to ``Agent(speech=...)`` to speak replies.

    Speech is used only for clients that negotiate ``audio.output``; others get text.
    """

    def __init__(self, native: _native.Speech) -> None:
        """Wraps a native speech model."""
        self._native = native

    @property
    def name(self) -> str:
        """The provider's model name."""
        return self._native.name

    @property
    def sample_rate(self) -> int:
        """Rate of the mono 16-bit audio the model produces."""
        return self._native.sample_rate

    def __repr__(self) -> str:
        """Shows the model name and rate."""
        return f"Speech({self.name!r}, {self.sample_rate} Hz)"


def openai_speech(
    model: str = "gpt-4o-mini-tts",
    voice: str = "alloy",
    base_url: str = "https://api.openai.com/v1",
    *,
    api_key_env: str | None = "OPENAI_API_KEY",
    sample_rate: int = 24_000,
) -> Speech:
    """An OpenAI-compatible ``/audio/speech`` endpoint returning raw PCM.

    OpenAI returns 24 kHz audio; set ``sample_rate`` for compatible servers that differ. The
    API key is read from ``api_key_env`` by the runtime and is never held by Python.
    """
    return Speech(_native.Speech.openai(model, voice, base_url, api_key_env, sample_rate))


def fake_speech(sample_rate: int = 16_000, ms_per_char: int = 10) -> Speech:
    """A deterministic tone, ``ms_per_char`` per character, for tests and offline work."""
    return Speech(_native.Speech.fake(sample_rate, ms_per_char))


def fake(scripts: Iterable[Iterable[Mapping[str, Any]]] | None = None) -> Model:
    """A scripted model for tests and offline development.

    Each script is one reply, a list of steps; the last script repeats::

        fake([
            [{"kind": "tool_call", "name": "lookup", "arguments": {"q": "cup"}}],
            [{"kind": "text", "text": "Found: {tool}", "delay_ms": 20}],
        ])

    ``{tool}`` is replaced with the latest tool result. With no scripts it echoes the user.
    """
    if scripts is None:
        return Model(_native.Model.fake(None))
    return Model(_native.Model.fake(json.dumps([list(s) for s in scripts])))


def echo(delay_ms: int = 0) -> Model:
    """Echoes the user word by word, ``delay_ms`` apart."""
    return fake([[{"kind": "echo", "delay_ms": delay_ms}]])
