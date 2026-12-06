"""Deepgram speech to text: one complete utterance per request (pre-recorded API)."""

from __future__ import annotations

import io
import wave
from typing import TYPE_CHECKING

from ..provider import Transcriber
from . import _http

if TYPE_CHECKING:
    from ..agent import Utterance


def wav(pcm: bytes, sample_rate: int) -> bytes:
    """Mono 16-bit PCM in a WAV container, so the service reads the format from the file."""
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return out.getvalue()


class Deepgram(Transcriber):
    """``POST /v1/listen`` with the utterance as WAV; returns the top transcript."""

    def __init__(
        self,
        model: str = "nova-3",
        *,
        language: str | None = "en",
        api_key_env: str = "DEEPGRAM_API_KEY",
        base_url: str = "https://api.deepgram.com",
    ) -> None:
        """Configures the model; the key is read from ``api_key_env`` per request."""
        self.model = model
        self.language = language
        self.api_key_env = api_key_env
        self.base_url = base_url

    async def transcribe(self, utterance: Utterance) -> str | None:
        """The utterance's text, or ``None`` when nothing was recognised."""
        params = {"model": self.model, "smart_format": "true"}
        if self.language:
            params["language"] = self.language
        headers = {
            "Authorization": f"Token {_http.api_key(self.api_key_env)}",
            "Content-Type": "audio/wav",
        }
        async with _http.client(self.base_url) as c:
            response = await c.post(
                "/v1/listen",
                params=params,
                headers=headers,
                content=wav(utterance.pcm, utterance.sample_rate),
            )
            await _http.raise_for_status(response, "Deepgram")
            body = response.json()
        try:
            text = body["results"]["channels"][0]["alternatives"][0]["transcript"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError("Deepgram returned no transcript field") from e
        return text.strip() or None

    def __repr__(self) -> str:
        """Shows the model; never the key."""
        return f"Deepgram({self.model!r})"
