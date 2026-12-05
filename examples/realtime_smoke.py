"""Realtime smoke: one typed turn through a realtime (speech-to-speech) model, end to end.

Serves a one-tool agent on localhost, connects as a client that accepts audio, types a
question that needs the tool, and checks that the reply arrives as text and audio. It prints
timings and sizes only, never a key or any audio.

Offline, with the scripted model (no network, no cost):

    python examples/realtime_smoke.py fake

Live providers make paid API calls. The runtime reads the key from the environment variable
the provider names (``OPENAI_API_KEY`` or ``GEMINI_API_KEY``); Python never holds it. Keep the
key in a file only you can read, outside the repository, and load it for this one command:

    (set -a; . ~/.sema-bench.env; set +a; python examples/realtime_smoke.py openai)
    (set -a; . ~/.sema-bench.env; set +a; python examples/realtime_smoke.py gemini)

Exit status is 0 when the turn completed with text, audio and the tool call, 1 otherwise.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time

import semafore as sf
from semafore.client import connect_agent
from semafore.testing import serve_in_thread

QUESTION = "Use the lookup tool to find my keys, then tell me where they are in one sentence."
TIMEOUT_S = 45


def make_realtime(provider: str) -> sf.models.Realtime:
    """The realtime model for ``provider``; a live one needs its key in the environment."""
    if provider == "fake":
        return sf.models.fake_realtime(
            [
                {"kind": "tool_call", "name": "lookup", "arguments": {"q": "keys"}},
                {"kind": "say", "text": "Your keys are on the table.", "ms_per_word": 80},
            ]
        )
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set in this process")
        return sf.models.openai_realtime(os.environ.get("SEMAFORE_REALTIME_MODEL", "gpt-realtime"))
    if provider == "gemini":
        if not os.environ.get("GEMINI_API_KEY"):
            sys.exit("GEMINI_API_KEY is not set in this process")
        return sf.models.gemini_live(os.environ.get("SEMAFORE_REALTIME_MODEL", "gemini-4-live"))
    sys.exit(f"unknown provider {provider!r}: use fake, openai or gemini")


def make_agent(realtime: sf.models.Realtime, calls: list[str]) -> sf.Agent:
    """A one-tool agent that records each lookup in ``calls``."""
    agent = sf.Agent(
        "realtime-smoke",
        sf.models.echo(),
        instructions="You help people find things. Always use the lookup tool. Be brief.",
        realtime=realtime,
    )

    @agent.tool
    async def lookup(ctx: sf.Context, q: str) -> str:
        """Find where an object is."""
        calls.append(q)
        return f"the {q} are on the kitchen table"

    return agent


async def one_turn(url: str) -> dict[str, object]:
    """Types the question and collects the reply until every audio chunk has ended."""
    conn = await connect_agent(url, optional=("audio.output",))
    async with conn:
        rate = (conn.audio_output or {}).get("sample_rate", 0)
        started = time.monotonic()
        conn.send_text(QUESTION)
        text, samples, first_audio = "", 0, None
        ended: set[int] = set()
        last_chunk = None
        while last_chunk is None or ended != set(range(1, last_chunk + 1)):
            frame = await asyncio.wait_for(conn.recv(), TIMEOUT_S)
            if frame is None:
                raise ConnectionError("the runtime closed the connection")
            p = frame["payload"]
            if frame["type"] == "output.delta":
                text += p["text"]
            elif frame["type"] == "output.audio":
                if first_audio is None:
                    first_audio = time.monotonic() - started
                samples += len(p["pcm"]) // 2
                if p["last"]:
                    ended.add(p["chunk_seq"])
            elif frame["type"] == "output.completed":
                last_chunk = p["last_chunk_seq"]
            elif frame["type"] == "runtime.error":
                raise RuntimeError(f"{p.get('code')}: {p.get('message')}")
        return {
            "text": text,
            "audio_ms": samples * 1000 // rate if rate else 0,
            "first_audio_s": first_audio,
            "total_s": time.monotonic() - started,
        }


def main() -> int:
    """Runs one turn and returns the exit status."""
    provider = sys.argv[1] if len(sys.argv) > 1 else "fake"
    realtime = make_realtime(provider)
    calls: list[str] = []
    agent = make_agent(realtime, calls)
    rates = f"{realtime.input_rate}/{realtime.output_rate}"
    print(f"provider={provider} model={realtime.name} rates={rates}")
    try:
        with serve_in_thread(agent) as url:
            result = asyncio.run(one_turn(url))
    except Exception as e:  # report the failure kind, never a traceback with request data
        print(f"FAILED: {type(e).__name__}: {e}")
        return 1
    first = result["first_audio_s"]
    print(f"reply: {result['text']!r}")
    print(
        f"audio {result['audio_ms']} ms, first audio "
        f"{'none' if first is None else f'{first:.2f} s'}, turn {result['total_s']:.2f} s, "
        f"tool calls {calls}"
    )
    ok = bool(result["text"]) and result["audio_ms"] > 0 and bool(calls)
    print("PASS" if ok else "FAILED: missing text, audio or the tool call")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
