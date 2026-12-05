"""Speech detectors for microphone tracks. Give one to ``Agent(vad=...)``."""

from __future__ import annotations

import os

from . import _native

__all__ = ["Vad", "silero"]

#: Where :func:`silero` looks when no path is given.
MODEL_ENV = "SEMAFORE_SILERO_MODEL"


class Vad:
    """A speech detector. Without one, agents use an energy detector that needs no model."""

    def __init__(self, native: _native.Vad) -> None:
        """Wraps a native detector."""
        self._native = native

    @property
    def name(self) -> str:
        """The detector's name."""
        return self._native.name

    def __repr__(self) -> str:
        """Shows the detector."""
        return f"Vad({self.name!r})"


def silero(path: str | os.PathLike[str] | None = None) -> Vad:
    """Silero VAD, which tells speech from other sound (music, tones, noise).

    ``path`` is the published ``silero_vad_16k_op15.onnx`` (v5 or later, MIT,
    github.com/snakers4/silero-vad); without it, ``$SEMAFORE_SILERO_MODEL`` is used. The model is
    never downloaded for you. It runs in Rust on the CPU in well under a millisecond per 32 ms
    frame, and a turn then needs 250 ms of speech.
    """
    if path is None:
        path = os.environ.get(MODEL_ENV)
        if not path:
            raise ValueError(f"pass the Silero model path or set {MODEL_ENV}")
    return Vad(_native.Vad.silero(os.fspath(path)))
