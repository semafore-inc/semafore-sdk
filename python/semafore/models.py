"""Model providers: streaming models implemented in the Rust runtime, or in Python.

Rust: OpenAI-compatible chat and speech, OpenAI Realtime, Gemini Live, vLLM-Omni and fakes.
Python (long tail, optional extras): :func:`anthropic`, :func:`deepgram`, :func:`elevenlabs`,
:func:`cartesia`, or your own provider through :func:`from_provider`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from . import _native
from . import provider as _provider
from .provider import ChatProvider, ProviderContext, SpeechProvider, Transcriber

if TYPE_CHECKING:
    from .providers.anthropic import Anthropic
    from .providers.deepgram import Deepgram

__all__ = [
    "ChatProvider",
    "Model",
    "Realtime",
    "Speech",
    "SpeechProvider",
    "Transcriber",
    "anthropic",
    "cartesia",
    "deepgram",
    "echo",
    "elevenlabs",
    "fake",
    "fake_realtime",
    "fake_speech",
    "from_provider",
    "gemini_live",
    "openai_compatible",
    "openai_realtime",
    "openai_speech",
    "vllm_omni",
]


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
        context: ProviderContext | None = None,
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
        return await self._native.complete(
            json.dumps(messages),
            max_tokens,
            None if context is None else json.dumps(asdict(context)),
        )

    def _bind(self, loop: asyncio.AbstractEventLoop) -> _native.Model:
        """The native model for an agent running on ``loop``."""
        return self._native

    def __repr__(self) -> str:
        """Shows the model name."""
        return f"Model({self.name!r})"


class PythonModel(Model):
    """A chat model written in Python (:class:`ChatProvider`)."""

    def __init__(self, provider: ChatProvider) -> None:
        """Wraps a Python provider; it runs on the agent's loop."""
        self.provider = provider

    @property
    def name(self) -> str:
        """The provider's model name."""
        return self.provider.name

    async def complete(
        self,
        prompt: str | Iterable[Mapping[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        context: ProviderContext | None = None,
    ) -> str:
        """Returns the provider's full reply; cancelling the awaiting task stops it."""
        if isinstance(prompt, str):
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        else:
            messages = [dict(m) for m in prompt]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        return await _provider.complete(self.provider, messages, max_tokens, context)

    def _bind(self, loop: asyncio.AbstractEventLoop) -> _native.Model:
        return _provider.bind_chat(self.provider, loop)


def openai_compatible(
    model: str,
    base_url: str = "https://api.openai.com/v1",
    *,
    api_key_env: str | None = "OPENAI_API_KEY",
    vision: bool = False,
) -> Model:
    """An OpenAI-compatible chat endpoint: OpenAI, vLLM, or vLLM served on Semafore.

    The API key is read from the ``api_key_env`` environment variable by the runtime and is
    never held by Python. Pass ``api_key_env=None`` for endpoints without a key.

    With ``vision=True`` the model is shown the newest still of every camera track
    (``video.input``) on each user turn, as ``image_url`` content parts.
    """
    return Model(_native.Model.openai_compatible(model, base_url, api_key_env, vision))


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

    def _bind(self, loop: asyncio.AbstractEventLoop) -> _native.Speech:
        """The native speech model for an agent running on ``loop``."""
        return self._native

    def __repr__(self) -> str:
        """Shows the model name and rate."""
        return f"Speech({self.name!r}, {self.sample_rate} Hz)"


class PythonSpeech(Speech):
    """A speech model written in Python (:class:`SpeechProvider`)."""

    def __init__(self, provider: SpeechProvider) -> None:
        """Wraps a Python provider; it runs on the agent's loop."""
        if not 8_000 <= provider.sample_rate <= 48_000:
            raise ValueError("sample_rate must be 8000 to 48000 Hz")
        self.provider = provider

    @property
    def name(self) -> str:
        """The provider's model name."""
        return self.provider.name

    @property
    def sample_rate(self) -> int:
        """Rate of the mono 16-bit audio the provider produces."""
        return self.provider.sample_rate

    def _bind(self, loop: asyncio.AbstractEventLoop) -> _native.Speech:
        return _provider.bind_speech(self.provider, loop)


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


class Realtime:
    """A realtime duplex model. Give one to ``Agent(realtime=...)`` to answer every turn with it.

    The runtime still detects when the user has finished speaking and when they interrupt;
    the model hears each utterance as audio and speaks the reply itself, so no transcriber
    or speech model is needed. Typed turns work too, and clients that do not negotiate
    ``audio.output`` get the reply as text.
    """

    def __init__(self, native: _native.Realtime) -> None:
        """Wraps a native realtime model."""
        self._native = native

    @property
    def name(self) -> str:
        """The provider's model name."""
        return self._native.name

    @property
    def input_rate(self) -> int:
        """Rate of the mono 16-bit audio the model hears."""
        return self._native.input_rate

    @property
    def output_rate(self) -> int:
        """Rate of the mono 16-bit audio the model speaks."""
        return self._native.output_rate

    def __repr__(self) -> str:
        """Shows the model name and rates."""
        return f"Realtime({self.name!r}, {self.input_rate}/{self.output_rate} Hz)"


def openai_realtime(
    model: str = "gpt-realtime",
    *,
    voice: str | None = None,
    url: str = "wss://api.openai.com/v1/realtime",
    api_key_env: str | None = "OPENAI_API_KEY",
    transcribe_model: str | None = "gpt-4o-mini-transcribe",
    vision: bool = False,
) -> Realtime:
    """OpenAI Realtime over WebSocket (24 kHz audio in and out).

    The provider's own turn detection is turned off: the runtime commits each utterance and
    asks for each reply. ``transcribe_model`` adds user transcripts to the conversation
    history; ``None`` turns them off. ``vision`` shows the newest camera frame as an image
    before each reply (``gpt-realtime`` and later). The API key is read from ``api_key_env``
    by the runtime and is never held by Python.
    """
    return Realtime(
        _native.Realtime.openai(model, url, api_key_env, voice, transcribe_model, vision)
    )


def gemini_live(
    model: str = "gemini-4-live",
    *,
    voice: str | None = None,
    url: str = (
        "wss://generativelanguage.googleapis.com/ws/"
        "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    ),
    api_key_env: str | None = "GEMINI_API_KEY",
    transcripts: bool = True,
) -> Realtime:
    """Gemini Live over WebSocket (16 kHz audio in, 24 kHz out).

    Gemini's own activity detection is turned off: the runtime marks each utterance. Gemini
    has no truncate message, so after an interruption the model keeps its full record of the
    reply rather than only what the user heard. Camera frames stream to it as video as the
    runtime accepts them (one per second by default). ``transcripts`` adds user and model
    transcripts. The API key is read from ``api_key_env`` by the runtime and is never held by
    Python.
    """
    return Realtime(_native.Realtime.gemini(model, url, api_key_env, voice, transcripts))


def vllm_omni(
    model: str,
    url: str,
    *,
    engine_revision: str,
    api_key_env: str | None = None,
    voice: str | None = None,
    ref_audio: str | None = None,
    input_rate: int = 16000,
    output_rate: int = 24000,
    truncate: bool = True,
    tool_calls: bool = False,
) -> Realtime:
    """Semafore's vLLM-Omni engine over its duplex WebSocket (``/v1/realtime?duplex=1``).

    ``engine_revision`` pins the deployment and must be immutable (not ``latest``, ``main`` or
    ``HEAD``). The engine's own turn taking is turned off: the runtime commits each utterance
    and asks for each reply. A reply the user cut off is truncated in the engine's history at
    the heard offset. The defaults fit MiniCPM-o (16 kHz in, 24 kHz out, truncate, no tools);
    the rates the engine reports must match or the session is refused. ``ref_audio`` is a
    ``data:audio/wav;base64,...`` voice prompt. An optional bearer key is read from
    ``api_key_env`` by the runtime.
    """
    return Realtime(
        _native.Realtime.vllm_omni(
            model,
            url,
            engine_revision,
            api_key_env,
            voice,
            ref_audio,
            input_rate,
            output_rate,
            truncate,
            tool_calls,
        )
    )


def fake_realtime(replies: Iterable[Mapping[str, Any]] = ()) -> Realtime:
    """A scripted realtime model for tests and offline work (24 kHz).

    Replies are used in order, then every reply says "ok"::

        fake_realtime([
            {"kind": "tool_call", "name": "lookup", "arguments": {"q": "keys"}},
            {"kind": "say", "text": "On the table.", "ms_per_word": 100},
        ])

    A ``say`` reply streams each word's transcript followed by ``ms_per_word`` of audio.
    """
    return Realtime(_native.Realtime.fake(json.dumps([dict(r) for r in replies])))


def fake(
    scripts: Iterable[Iterable[Mapping[str, Any]]] | None = None, *, vision: bool = False
) -> Model:
    """A scripted model for tests and offline development.

    Each script is one reply, a list of steps; the last script repeats::

        fake([
            [{"kind": "tool_call", "name": "lookup", "arguments": {"q": "cup"}}],
            [{"kind": "text", "text": "Found: {tool}", "delay_ms": 20}],
        ])

    ``{tool}`` is replaced with the latest tool result. With no scripts it echoes the user.
    With ``vision=True`` it is shown camera stills; the step ``{"kind": "images"}`` replies
    with what it was shown, such as ``1 image: image/jpeg 48000 bytes``.
    """
    if scripts is None:
        return Model(_native.Model.fake(None, vision))
    return Model(_native.Model.fake(json.dumps([list(s) for s in scripts]), vision))


def echo(delay_ms: int = 0) -> Model:
    """Echoes the user word by word, ``delay_ms`` apart."""
    return fake([[{"kind": "echo", "delay_ms": delay_ms}]])


def from_provider(provider: ChatProvider | SpeechProvider) -> Model | Speech:
    """A model the agent can use, from a provider written in Python.

    A :class:`ChatProvider` becomes a :class:`Model` (``Agent(model)``, ``slow``, ``models``),
    a :class:`SpeechProvider` a :class:`Speech` (``Agent(speech=...)``). Transcribers need no
    wrapping: pass them to ``Agent(transcriber=...)``.
    """
    if isinstance(provider, ChatProvider):
        return PythonModel(provider)
    if isinstance(provider, SpeechProvider):
        return PythonSpeech(provider)
    raise TypeError("expected a ChatProvider or SpeechProvider")


def anthropic(
    model: str = "claude-opus-5-5",
    *,
    effort: str | None = "low",
    max_tokens: int = 16_000,
    fallbacks: bool = True,
    vision: bool = True,
    api_key_env: str = "ANTHROPIC_API_KEY",
    base_url: str | None = None,
) -> Model:
    """Claude through the Anthropic Messages API (needs ``pip install 'semafore[anthropic]'``).

    Streams text and tool calls. ``effort`` (``low`` to ``max``, or ``None`` for the model's
    default) trades depth for latency; ``low`` suits spoken replies. With ``fallbacks`` a
    reply the model declines is retried on the server's fallback model in the same call.
    The key is read from ``api_key_env`` on each request and is never stored or printed.
    """
    from .providers.anthropic import Anthropic

    provider: Anthropic = Anthropic(
        model,
        effort=effort,
        max_tokens=max_tokens,
        fallbacks=fallbacks,
        vision=vision,
        api_key_env=api_key_env,
        base_url=base_url,
    )
    return PythonModel(provider)


def deepgram(
    model: str = "nova-3",
    *,
    language: str | None = "en",
    api_key_env: str = "DEEPGRAM_API_KEY",
    base_url: str = "https://api.deepgram.com",
) -> Deepgram:
    """Deepgram speech to text for ``Agent(transcriber=...)`` (``semafore[providers]``).

    Each detected utterance is sent once, whole, to the pre-recorded endpoint: the runtime
    has already decided where the turn ends, so streaming recognition would add nothing.
    """
    from .providers.deepgram import Deepgram

    return Deepgram(model, language=language, api_key_env=api_key_env, base_url=base_url)


def elevenlabs(
    voice: str,
    model: str = "eleven_flash_v2_5",
    *,
    sample_rate: int = 24_000,
    api_key_env: str = "ELEVENLABS_API_KEY",
    base_url: str = "https://api.elevenlabs.io",
) -> Speech:
    """ElevenLabs streaming speech as raw PCM (``semafore[providers]``).

    ``voice`` is a voice ID; the session's voice, when set, overrides it.
    ``sample_rate`` is one of 16000, 22050, 24000 or 44100 (44.1 kHz needs a Pro plan).
    """
    from .providers.elevenlabs import ElevenLabs

    return PythonSpeech(
        ElevenLabs(
            voice, model, sample_rate=sample_rate, api_key_env=api_key_env, base_url=base_url
        )
    )


def cartesia(
    voice: str,
    model: str = "sonic-3.6",
    *,
    sample_rate: int = 24_000,
    language: str | None = "en",
    api_key_env: str = "CARTESIA_API_KEY",
    base_url: str = "https://api.cartesia.ai",
) -> Speech:
    """Cartesia Sonic streaming speech as raw PCM (``semafore[providers]``).

    ``voice`` is a voice ID; the session's voice, when set, overrides it.
    """
    from .providers.cartesia import Cartesia

    return PythonSpeech(
        Cartesia(
            voice,
            model,
            sample_rate=sample_rate,
            language=language,
            api_key_env=api_key_env,
            base_url=base_url,
        )
    )
