"""Python-written providers: the bridge into the runtime, and the long-tail providers.

The bridge is driven by scripted providers through the real runtime over WebSocket. The
Anthropic, Deepgram, ElevenLabs and Cartesia providers run against a local HTTP server that
records each request and answers with a canned response: no network, no keys, no cost.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
import wave
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
import semafore as sf
from semafore.client import connect_agent
from semafore.provider import ChatRequest, ImageInput, Message, ProviderFailed, ToolCall
from semafore.providers.anthropic import FALLBACK_BETA, Anthropic
from semafore.testing import serve_in_thread
from test_agent import _pcm, frames_until, run

# ---- a local HTTP server ---------------------------------------------------------------


@dataclass
class Recorded:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


@dataclass
class Canned:
    status: int = 200
    body: bytes = b""
    content_type: str = "application/json"


@dataclass
class FakeService:
    url: str
    responses: list[Canned]
    requests: list[Recorded] = field(default_factory=list)


@contextmanager
def fake_service(*responses: Canned) -> Iterator[FakeService]:
    service = FakeService("", list(responses))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            service.requests.append(
                Recorded("POST", self.path, {k.lower(): v for k, v in self.headers.items()}, body)
            )
            canned = service.responses.pop(0) if service.responses else Canned(500, b"{}")
            self.send_response(canned.status)
            self.send_header("Content-Type", canned.content_type)
            self.send_header("Content-Length", str(len(canned.body)))
            self.end_headers()
            self.wfile.write(canned.body)

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    service.url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield service
    finally:
        server.shutdown()


# ---- the bridge, with scripted providers -------------------------------------------------


class ScriptedChat(sf.models.ChatProvider):
    """Calls ``lookup`` on the first request, then answers with the tool's result."""

    name = "scripted"
    tool_calls = True
    vision = True

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def stream(self, request: ChatRequest) -> AsyncIterator[str | ToolCall]:
        self.requests.append(request)
        tool = next((m for m in request.messages if m.role == "tool"), None)
        if tool is None:
            yield "Let me look. "
            yield ToolCall("call_1", "lookup", json.dumps({"q": "cup"}))
            return
        for word in ("Found: ", tool.content):
            await asyncio.sleep(0.005)
            yield word


def test_a_python_chat_provider_streams_and_calls_tools_through_the_runtime():
    provider = ScriptedChat()
    agent = sf.Agent("py-chat", sf.models.from_provider(provider), instructions="Be brief.")

    @agent.tool
    async def lookup(q: str) -> dict:
        return {"where": f"{q} is on the shelf"}

    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_text("where is my cup?")
                frames = await frames_until(conn, "output.completed")
                return "".join(f["payload"]["text"] for f in frames if f["type"] == "output.delta")

        reply = run(main())
    assert reply.startswith("Let me look. Found: ")
    assert "cup is on the shelf" in reply
    first, second = provider.requests
    assert [m.role for m in first.messages] == ["system", "user"]
    assert first.messages[0].content.startswith("Be brief.")
    assert first.tools[0]["name"] == "lookup"
    assistant = next(m for m in second.messages if m.role == "assistant")
    assert assistant.tool_calls == (ToolCall("call_1", "lookup", '{"q": "cup"}'),)
    result = next(m for m in second.messages if m.role == "tool")
    assert result.tool_call_id == "call_1" and "shelf" in result.content


class Stalling(sf.models.ChatProvider):
    name = "stalling"

    def __init__(self) -> None:
        self.cancelled = threading.Event()

    async def stream(self, request: ChatRequest) -> AsyncIterator[str]:
        yield "Starting a long answer"
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        yield "never"


def test_an_interrupt_cancels_the_python_provider_task():
    provider = Stalling()
    agent = sf.Agent("stall", sf.models.from_provider(provider))
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_text("talk")
                await frames_until(conn, "output.delta")
                conn.interrupt()
                frames = await frames_until(conn, "output.invalidated")
                assert all(f["payload"].get("text") != "never" for f in frames)

        run(main())
        assert provider.cancelled.wait(5), "the provider task was not cancelled"


class Failing(sf.models.ChatProvider):
    name = "failing"

    async def stream(self, request: ChatRequest) -> AsyncIterator[str]:
        yield "Half"
        raise RuntimeError("secret upstream body: do not show")


def test_a_failing_provider_fails_the_reply_without_leaking_its_error():
    agent = sf.Agent("fail", sf.models.from_provider(Failing()))
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_text("go")
                frames = await frames_until(conn, "runtime.error")
                assert frames[-1]["payload"]["code"] == "model_failed"
                return frames[-1]["payload"]["message"]

        reason = run(main())
    assert "failing failed (RuntimeError)" in reason
    assert "secret" not in reason


class OddChunks(sf.models.SpeechProvider):
    """10 ms of silence per character, delivered in odd-sized pieces."""

    name = "odd"
    sample_rate = 16_000

    def __init__(self) -> None:
        self.voices: list[str | None] = []

    async def synthesize(self, text: str, voice: str | None) -> AsyncIterator[bytes]:
        self.voices.append(voice)
        pcm = bytes(320 * len(text))
        for i in range(0, len(pcm), 333):
            yield pcm[i : i + 333]


def test_a_python_speech_provider_speaks_replies_with_whole_samples():
    speech = OddChunks()
    agent = sf.Agent(
        "py-speech",
        sf.models.fake([[{"kind": "text", "text": "Hello there."}]]),
        speech=sf.models.from_provider(speech),
    )
    assert agent.speech is not None and agent.speech.sample_rate == 16_000
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, optional=("audio.output",)) as conn:
                assert conn.audio_output is not None
                assert conn.audio_output["sample_rate"] == 16_000
                conn.send_text("hi")
                total = 0
                last = False
                while not last:
                    frame = await asyncio.wait_for(conn.recv(), 5)
                    assert frame is not None
                    if frame["type"] == "output.audio":
                        total += len(frame["payload"]["pcm"])
                        last = frame["payload"]["last"]
                return total

        total = run(main())
    assert total == 320 * len("Hello there.")
    assert speech.voices == [None]


def test_python_models_complete_directly_and_validate_providers():
    model = sf.models.from_provider(ScriptedChat())
    assert isinstance(model, sf.models.Model) and model.name == "scripted"
    assert asyncio.run(model.complete("hi")) == "Let me look. "
    with pytest.raises(TypeError):
        sf.models.from_provider(object())  # type: ignore[arg-type]

    class TooFast(OddChunks):
        sample_rate = 96_000

    with pytest.raises(ValueError):
        sf.models.from_provider(TooFast())


# ---- Anthropic ---------------------------------------------------------------------------


def sse(*events: dict[str, Any]) -> Canned:
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return Canned(200, body.encode(), "text/event-stream")


def message_stream(blocks: list[tuple[dict[str, Any], list[dict[str, Any]]]], stop: str) -> Canned:
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        }
    ]
    for index, (start, deltas) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events += [{"type": "content_block_delta", "index": index, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": index})
    events.append(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 20},
        }
    )
    events.append({"type": "message_stop"})
    return sse(*events)


THINK = (
    {"type": "thinking", "thinking": "", "signature": ""},
    [{"type": "signature_delta", "signature": "sig-1"}],
)


def text(*parts: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return {"type": "text", "text": ""}, [{"type": "text_delta", "text": p} for p in parts]


TOOL_TURN = message_stream(
    [
        THINK,
        text("Let me ", "check."),
        (
            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
            [
                {"type": "input_json_delta", "partial_json": '{"q": "cu'},
                {"type": "input_json_delta", "partial_json": 'p"}'},
            ],
        ),
    ],
    "tool_use",
)

TOOLS = ({"name": "lookup", "description": "Find things.", "parameters": {"type": "object"}},)


async def collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [x async for x in stream]


def test_claude_streams_text_and_tool_calls_and_replays_its_turns(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    first_request = ChatRequest(
        messages=(
            Message("system", "Be brief."),
            Message(
                "user", "where is my cup?", images=(ImageInput("image/jpeg", b"\xff\xd8\xff"),)
            ),
        ),
        tools=TOOLS,
    )
    with fake_service(TOOL_TURN, message_stream([text("On the shelf.")], "end_turn")) as svc:
        claude = Anthropic(base_url=svc.url)
        out = asyncio.run(collect(claude.stream(first_request)))
        assert out == ["Let me ", "check.", ToolCall("toolu_1", "lookup", '{"q": "cup"}')]

        second = ChatRequest(
            messages=(
                *first_request.messages,
                Message("assistant", "Let me check.", tool_calls=(out[-1],)),
                Message("tool", '{"where": "shelf"}', tool_call_id="toolu_1"),
            ),
            tools=TOOLS,
        )
        assert asyncio.run(collect(claude.stream(second))) == ["On the shelf."]

    first, replay = svc.requests
    assert first.path == "/v1/messages"
    assert first.headers["authorization"] == "Bearer test-key-not-real"
    assert FALLBACK_BETA in first.headers["anthropic-beta"]
    body = first.json()
    assert body["model"] == "claude-opus-5-5" and body["stream"] is True
    assert body["system"] == "Be brief."
    assert body["output_config"] == {"effort": "low"}
    assert body["fallbacks"] == "default"
    assert "temperature" not in body
    assert body["tools"] == [
        {"name": "lookup", "description": "Find things.", "input_schema": {"type": "object"}}
    ]
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/"},
                },
                {"type": "text", "text": "where is my cup?"},
            ],
        }
    ]
    # The tool turn goes back exactly as Claude produced it, thinking block included.
    messages = replay.json()["messages"]
    assert messages[1] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig-1"},
            {"type": "text", "text": "Let me check."},
            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "cup"}},
        ],
    }
    assert messages[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"where": "shelf"}'}
        ],
    }


def test_claude_sends_a_changed_turn_as_text_and_reports_refusals(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    refusal = message_stream([text("I can")], "refusal")
    with fake_service(message_stream([text("A long answer.")], "end_turn"), refusal) as svc:
        claude = Anthropic("claude-haiku-5-5", effort=None, base_url=svc.url)
        asyncio.run(collect(claude.stream(ChatRequest((Message("user", "hi"),)))))
        trimmed = ChatRequest(
            (Message("user", "hi"), Message("assistant", "A long"), Message("user", "and?"))
        )
        with pytest.raises(ProviderFailed, match="declined"):
            asyncio.run(collect(claude.stream(trimmed)))
    body = svc.requests[1].json()
    assert body["messages"][1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "A long"}],
    }
    # No fallbacks for a model without them, no effort when left to the model.
    assert "fallbacks" not in body and "output_config" not in body
    assert "anthropic-beta" not in svc.requests[1].headers


def test_claude_needs_its_key_and_never_shows_it(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    claude = Anthropic()
    with pytest.raises(RuntimeError, match="set ANTHROPIC_API_KEY"):
        asyncio.run(collect(claude.stream(ChatRequest((Message("user", "hi"),)))))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    assert "test-key" not in repr(claude) and "test-key" not in repr(sf.models.anthropic())
    with pytest.raises(ValueError):
        Anthropic(effort="extreme")


def test_claude_answers_through_the_runtime_with_a_tool(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    with fake_service(TOOL_TURN, message_stream([text("On the shelf.")], "end_turn")) as svc:
        agent = sf.Agent("claude", sf.models.anthropic(base_url=svc.url))

        @agent.tool
        async def lookup(q: str) -> dict:
            return {"where": "shelf"}

        with serve_in_thread(agent) as url:

            async def main():
                async with await connect_agent(url) as conn:
                    conn.send_text("where is my cup?")
                    return await conn.reply()

            assert run(main()) == "Let me check.On the shelf."
    tool_result = svc.requests[1].json()["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_1"
    assert json.loads(tool_result["content"]) == {"where": "shelf"}


# ---- Deepgram ----------------------------------------------------------------------------


def transcript(text: str) -> Canned:
    body = {"results": {"channels": [{"alternatives": [{"transcript": text, "confidence": 0.9}]}]}}
    return Canned(200, json.dumps(body).encode())


def test_deepgram_transcribes_each_utterance_through_the_runtime(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key-not-real")
    with fake_service(transcript("where is my cup")) as svc:
        agent = sf.Agent(
            "ears", sf.models.echo(delay_ms=1), transcriber=sf.models.deepgram(base_url=svc.url)
        )
        with serve_in_thread(agent) as url:

            async def main():
                async with await connect_agent(
                    url, required=("text.control", "audio.input")
                ) as conn:
                    mic = conn.open_audio("mic", sample_rate=16_000)
                    await frames_until(conn, "command.ack")
                    audio = _pcm(0.4, False) + _pcm(0.8, True) + _pcm(1.0, False)
                    for i in range(0, len(audio), 640):
                        mic.send_pcm(audio[i : i + 640])
                    return await conn.reply()

            assert run(main()) == "where is my cup"
    (req,) = svc.requests
    assert req.path.startswith("/v1/listen?")
    assert "model=nova-3" in req.path and "language=en" in req.path
    assert req.headers["authorization"] == "Token test-key-not-real"
    assert req.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(req.body)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16_000)
        assert 1.0 < w.getnframes() / 16_000 < 1.3  # the speech plus pre-roll


def test_deepgram_ignores_silence_and_reports_errors_safely(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key-not-real")
    utterance = sf.Utterance("mic", bytes(3200), 16_000, 0.0, 0.1)
    with fake_service(transcript("  "), Canned(401, b'{"err_msg": "bad key"}')) as svc:
        dg = sf.models.deepgram(base_url=svc.url, language=None)
        assert asyncio.run(dg.transcribe(utterance)) is None
        with pytest.raises(RuntimeError) as e:
            asyncio.run(dg.transcribe(utterance))
    assert e.value.client_message == "Deepgram returned HTTP 401"  # type: ignore[attr-defined]
    assert "language" not in svc.requests[0].path


# ---- ElevenLabs and Cartesia -------------------------------------------------------------


def test_elevenlabs_streams_raw_pcm_for_the_voice(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key-not-real")
    audio = bytes(range(256)) * 40
    with fake_service(Canned(200, audio, "application/octet-stream"), Canned(200, b"")) as svc:
        speech = sf.models.elevenlabs("voice-a", sample_rate=16_000, base_url=svc.url)
        assert isinstance(speech, sf.models.PythonSpeech) and speech.sample_rate == 16_000
        provider = speech.provider
        got = asyncio.run(collect(provider.synthesize("Hello.", None)))
        asyncio.run(collect(provider.synthesize("Hi.", "voice-b")))
    assert b"".join(got) == audio
    first, second = svc.requests
    assert first.path == "/v1/text-to-speech/voice-a/stream?output_format=pcm_16000"
    assert first.headers["xi-api-key"] == "test-key-not-real"
    assert first.json() == {"text": "Hello.", "model_id": "eleven_flash_v2_5"}
    assert second.path.startswith("/v1/text-to-speech/voice-b/stream")
    with pytest.raises(ValueError):
        sf.models.elevenlabs("v", sample_rate=48_000)


def test_cartesia_speaks_through_the_runtime(monkeypatch):
    monkeypatch.setenv("CARTESIA_API_KEY", "test-key-not-real")
    audio = bytes(2 * 24_000 // 10)  # 100 ms at 24 kHz
    with fake_service(Canned(200, audio, "application/octet-stream")) as svc:
        agent = sf.Agent(
            "voice",
            sf.models.fake([[{"kind": "text", "text": "Hi."}]]),
            speech=sf.models.cartesia("voice-c", base_url=svc.url),
        )
        with serve_in_thread(agent) as url:

            async def main():
                async with await connect_agent(url, optional=("audio.output",)) as conn:
                    conn.send_text("hi")
                    total, last = 0, False
                    while not last:
                        frame = await asyncio.wait_for(conn.recv(), 5)
                        assert frame is not None
                        if frame["type"] == "output.audio":
                            total += len(frame["payload"]["pcm"])
                            last = frame["payload"]["last"]
                    return total

            assert run(main()) == len(audio)
    (req,) = svc.requests
    assert req.path == "/tts/bytes"
    assert req.headers["authorization"] == "Bearer test-key-not-real"
    assert req.headers["cartesia-version"] == "2026-08-14"
    assert req.json() == {
        "model_id": "sonic-3.6",
        "transcript": "Hi.",
        "voice": "voice-c",
        "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24_000},
        "language": "en",
    }


def test_a_speech_provider_error_ends_the_audio_and_leaks_nothing(monkeypatch):
    monkeypatch.setenv("CARTESIA_API_KEY", "test-key-not-real")
    with fake_service(Canned(402, b'{"error": "payment required, account 1234"}')) as svc:
        agent = sf.Agent(
            "voice",
            sf.models.fake([[{"kind": "text", "text": "Hi."}]]),
            speech=sf.models.cartesia("voice-c", base_url=svc.url),
        )
        with serve_in_thread(agent) as url:

            async def main():
                async with await connect_agent(url, optional=("audio.output",)) as conn:
                    conn.send_text("hi")
                    frames: list[dict] = []
                    while not any(
                        f["type"] == "output.audio" and f["payload"]["last"] for f in frames
                    ):
                        frame = await asyncio.wait_for(conn.recv(), 5)
                        assert frame is not None
                        frames.append(frame)
                    return frames

            frames = run(main())
    # The text still arrives; the chunk's audio ends at once (the failure is logged).
    assert "".join(f["payload"]["text"] for f in frames if f["type"] == "output.delta") == "Hi."
    assert sum(len(f["payload"]["pcm"]) for f in frames if f["type"] == "output.audio") == 0
    assert "1234" not in repr(frames)
