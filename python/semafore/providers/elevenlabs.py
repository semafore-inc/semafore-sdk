"""ElevenLabs streaming text to speech as raw PCM."""

from __future__ import annotations

from collections.abc import AsyncIterator

from ..provider import SpeechProvider
from . import _http

RATES = (16_000, 22_050, 24_000, 44_100)
CHUNK_BYTES = 4_096


class ElevenLabs(SpeechProvider):
    """``POST /v1/text-to-speech/{voice}/stream?output_format=pcm_<rate>``."""

    def __init__(
        self,
        voice: str,
        model: str = "eleven_flash_v2_5",
        *,
        sample_rate: int = 24_000,
        api_key_env: str = "ELEVENLABS_API_KEY",
        base_url: str = "https://api.elevenlabs.io",
    ) -> None:
        """Configures voice and model; the key is read from ``api_key_env`` per request."""
        if sample_rate not in RATES:
            raise ValueError(f"ElevenLabs PCM rates are {RATES}")
        if not voice:
            raise ValueError("ElevenLabs needs a voice ID")
        self.voice = voice
        self.name = model
        self.sample_rate = sample_rate
        self.api_key_env = api_key_env
        self.base_url = base_url

    async def synthesize(self, text: str, voice: str | None) -> AsyncIterator[bytes]:
        """Streams the audio as the service produces it."""
        headers = {"xi-api-key": _http.api_key(self.api_key_env)}
        body = {"text": text, "model_id": self.name}
        async with _http.client(self.base_url) as c:
            async with c.stream(
                "POST",
                f"/v1/text-to-speech/{voice or self.voice}/stream",
                params={"output_format": f"pcm_{self.sample_rate}"},
                headers=headers,
                json=body,
            ) as response:
                await _http.raise_for_status(response, "ElevenLabs")
                async for piece in response.aiter_bytes(CHUNK_BYTES):
                    yield piece

    def __repr__(self) -> str:
        """Shows the model and voice; never the key."""
        return f"ElevenLabs({self.name!r}, voice={self.voice!r})"
