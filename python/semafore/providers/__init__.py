"""Long-tail providers written in Python: Anthropic, Deepgram, ElevenLabs and Cartesia.

Use them through :mod:`semafore.models` (``sf.models.anthropic(...)`` and so on). Each needs
an optional extra: ``semafore[anthropic]`` for Claude, ``semafore[providers]`` (``httpx``) for
the speech services. Keys are read from the environment on each request, never stored or
printed. A provider moves to Rust when the TypeScript SDK needs it.
"""
