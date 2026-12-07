"""The agents the browser demo serves: an offline one, and live ones on real providers.

Live agents read API keys from the environment when they first call a provider; this module
only checks that the variables are set, never reads or prints their values. Every live turn is
a paid call to the chosen providers.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

import semafore as sf
from ball_world import BallWorld

INSTRUCTIONS = (
    "You are a helpful voice assistant that can see through the user's camera. Answer in one"
    " or two short spoken sentences, without lists or markdown. When the user asks what you"
    " see, describe the newest camera image."
)

LONG_REPLY = (
    " Here is a long answer so you can talk over it. It keeps going for a while, sentence"
    " after sentence. Each sentence is spoken as its own chunk. When you speak, the runtime"
    " should stop me within a few hundred milliseconds. Then it keeps only what you heard."
    " If you stay quiet, I simply finish. That is the whole demo."
)

MODES = ("cascade", "openai-realtime", "gemini-live")
CHATS = ("anthropic", "openai")
SPEECHES = ("openai", "elevenlabs", "cartesia")
SILERO_ENV = "SEMAFORE_SILERO_MODEL"


@dataclass(frozen=True)
class LiveChoice:
    """Which providers a live demo uses."""

    mode: str = "cascade"
    chat: str = "anthropic"
    chat_model: str | None = None
    speech: str = "openai"
    voice: str | None = None

    def __post_init__(self) -> None:
        """Rejects unknown names and missing required options before anything starts."""
        if self.mode not in MODES:
            raise ValueError(f"mode is one of {', '.join(MODES)}")
        if self.chat not in CHATS:
            raise ValueError(f"chat is one of {', '.join(CHATS)}")
        if self.speech not in SPEECHES:
            raise ValueError(f"speech is one of {', '.join(SPEECHES)}")
        if self.mode == "cascade":
            if self.chat == "openai" and not self.chat_model:
                raise ValueError("--chat openai needs --chat-model (an OpenAI vision model)")
            if self.speech in ("elevenlabs", "cartesia") and not self.voice:
                raise ValueError(f"--speech {self.speech} needs --voice (a voice ID)")


def required_env(choice: LiveChoice) -> tuple[str, ...]:
    """The API key variables ``choice`` needs, in a stable order without repeats."""
    if choice.mode == "openai-realtime":
        return ("OPENAI_API_KEY",)
    if choice.mode == "gemini-live":
        return ("GEMINI_API_KEY",)
    chat = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[choice.chat]
    speech = {
        "openai": "OPENAI_API_KEY",
        "elevenlabs": "ELEVENLABS_API_KEY",
        "cartesia": "CARTESIA_API_KEY",
    }[choice.speech]
    return tuple(dict.fromkeys((chat, "DEEPGRAM_API_KEY", speech)))


def missing_env(choice: LiveChoice, env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The required variables that are unset or blank (names only)."""
    env = os.environ if env is None else env
    return tuple(name for name in required_env(choice) if not env.get(name, "").strip())


def vad(env: Mapping[str, str] | None = None) -> sf.vad.Vad | None:
    """Silero when ``$SEMAFORE_SILERO_MODEL`` is set, else the runtime's energy detector."""
    env = os.environ if env is None else env
    path = env.get(SILERO_ENV)
    return sf.vad.silero(path) if path else None


def offline_agent() -> sf.Agent:
    """Scripted vision model, tone speech and a length-only transcriber: no network or keys."""
    model = sf.models.fake(
        [[{"kind": "images"}, {"kind": "text", "text": LONG_REPLY, "delay_ms": 20}]],
        vision=True,
    )
    agent = sf.Agent(
        "browser-demo",
        model,
        instructions="Describe what the camera shows and answer briefly.",
        speech=sf.models.fake_speech(sample_rate=24_000, ms_per_char=45),
        world=BallWorld(),
    )

    @agent.transcriber
    async def transcribe(ctx: sf.Context, utterance: sf.Utterance) -> str | None:
        return f"(you spoke for {utterance.duration:.1f} s)"

    return agent


def live_agent(choice: LiveChoice) -> sf.Agent:
    """An agent on real providers. Raises ``RuntimeError`` naming any unset key variable."""
    missing = missing_env(choice)
    if missing:
        raise RuntimeError(f"set {', '.join(missing)} to run this live demo")
    if choice.mode == "openai-realtime":
        realtime = sf.models.openai_realtime(voice=choice.voice, vision=True)
        return _realtime_agent(realtime)
    if choice.mode == "gemini-live":
        return _realtime_agent(sf.models.gemini_live(voice=choice.voice))
    return sf.Agent(
        "browser-demo-live",
        _chat(choice),
        instructions=INSTRUCTIONS,
        speech=_speech(choice),
        transcriber=sf.models.deepgram(),
        vad=vad(),
        world=BallWorld(),
    )


def _realtime_agent(realtime: sf.models.Realtime) -> sf.Agent:
    # The realtime model answers every turn; the chat model is required but never called.
    return sf.Agent(
        "browser-demo-live",
        sf.models.echo(),
        instructions=INSTRUCTIONS,
        realtime=realtime,
        vad=vad(),
        world=BallWorld(),
    )


def _chat(choice: LiveChoice) -> sf.models.Model:
    if choice.chat == "anthropic":
        return sf.models.anthropic(model=choice.chat_model or "claude-opus-5-5")
    return sf.models.openai_compatible(choice.chat_model or "", vision=True)


def _speech(choice: LiveChoice) -> sf.models.Speech:
    if choice.speech == "elevenlabs":
        return sf.models.elevenlabs(choice.voice or "")
    if choice.speech == "cartesia":
        return sf.models.cartesia(choice.voice or "")
    return sf.models.openai_speech(voice=choice.voice or "alloy")
