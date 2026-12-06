"""Cartesia Sonic streaming text to speech as raw PCM (``/tts/bytes``)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from ..provider import SpeechProvider
from . import _http

API_VERSION = "2026-08-14"
CHUNK_BYTES = 4_096


class Cartesia(SpeechProvider):
    """``POST /tts/bytes`` with a raw ``pcm_s16le`` output format."""

    def __init__(
        self,
        voice: str,
        model: str = "sonic-3.6",
        *,
        sample_rate: int = 24_000,
        language: str | None = "en",
        api_key_env: str = "CARTESIA_API_KEY",
        base_url: str = "https://api.cartesia.ai",
    ) -> None:
        """Configures voice and model; the key is read from ``api_key_env`` per request."""
        if not 8_000 <= sample_rate <= 48_000:
            raise ValueError("sample_rate must be 8000 to 48000 Hz")
        if not voice:
            raise ValueError("Cartesia needs a voice ID")
        self.voice = voice
        self.name = model
        self.sample_rate = sample_rate
        self.language = language
        self.api_key_env = api_key_env
        self.base_url = base_url

    def body(self, text: str, voice: str | None) -> dict[str, Any]:
        """The request body."""
        body: dict[str, Any] = {
            "model_id": self.name,
            "transcript": text,
            "voice": voice or self.voice,
            "output_format": {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": self.sample_rate,
            },
        }
        if self.language:
            body["language"] = self.language
        return body

    async def synthesize(self, text: str, voice: str | None) -> AsyncIterator[bytes]:
        """Streams the audio as the service produces it."""
        headers = {
            "Authorization": f"Bearer {_http.api_key(self.api_key_env)}",
            "Cartesia-Version": API_VERSION,
        }
        async with _http.client(self.base_url) as c:
            async with c.stream(
                "POST", "/tts/bytes", headers=headers, json=self.body(text, voice)
            ) as response:
                await _http.raise_for_status(response, "Cartesia")
                async for piece in response.aiter_bytes(CHUNK_BYTES):
                    yield piece

    def __repr__(self) -> str:
        """Shows the model and voice; never the key."""
        return f"Cartesia({self.name!r}, voice={self.voice!r})"
