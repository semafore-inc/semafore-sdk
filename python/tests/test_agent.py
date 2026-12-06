from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Literal

import pytest
import semafore as sf
from semafore._schema import parameters_schema
from semafore.client import RuntimeRefused, connect_agent
from semafore.testing import run_conformance, serve_in_thread

CONFORMANCE = Path(__file__).resolve().parents[3] / "protocol" / "runtime" / "conformance"


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=30))


async def frames_until(conn, kind: str, *, match=lambda f: True) -> list[dict]:
    out = []
    async for frame in conn:
        out.append(frame)
        if frame["type"] == kind and match(frame):
            return out
    raise AssertionError(f"connection closed before {kind}")


def test_conformance_transcripts_pass_through_the_binding():
    reports = run_conformance(CONFORMANCE)
    assert len(reports) >= 5
    failed = [r for r in reports if not r["ok"]]
    assert not failed, failed


def test_echo_turn_streams_a_reply():
    agent = sf.Agent("echo", sf.models.echo(delay_ms=1))
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                assert "text.control" in conn.features
                conn.send_text("hello there")
                assert await conn.reply() == "hello there"

        run(main())


def test_tool_round_trip_with_context_and_schema():
    model = sf.models.fake(
        [
            [
                {
                    "kind": "tool_call",
                    "name": "lookup_recipe",
                    "arguments": {"dish": "pancakes", "servings": 2},
                }
            ],
            [{"kind": "text", "text": "Recipe: {tool}"}],
        ]
    )
    agent = sf.Agent("cook", model)
    seen = {}

    @agent.tool
    async def lookup_recipe(ctx: sf.Context, dish: str, servings: int = 1) -> dict:
        """Find a recipe."""
        seen["session"] = ctx.session_id
        return {"dish": dish, "servings": servings}

    tool = agent._tools["lookup_recipe"]
    assert tool.description == "Find a recipe."
    assert tool.parameters["required"] == ["dish"]
    assert tool.parameters["properties"]["servings"] == {"type": "integer"}

    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_text("pancakes please")
                reply = await conn.reply()
                assert reply == 'Recipe: {"dish":"pancakes","servings":2}'
                assert seen["session"] == conn.session_id

        run(main())


def test_write_tools_are_refused_until_durable_actions_exist():
    agent = sf.Agent("x", sf.models.echo())
    with pytest.raises(TypeError, match="agent.action"):
        agent.tool(effect="write")


def test_schema_from_type_hints():
    def f(a: str, b: list[int], c: Literal["x", "y"], d: float | None = None) -> None: ...

    s = parameters_schema(f, 0)
    assert s["required"] == ["a", "b", "c"]
    assert s["properties"]["b"] == {"type": "array", "items": {"type": "integer"}}
    assert s["properties"]["c"] == {"enum": ["x", "y"]}
    assert s["properties"]["d"] == {"type": "number"}


def build_perception_agent(slow_task_s: float) -> sf.Agent:
    agent = sf.Agent("vision", sf.models.echo())

    async def identify(ctx: sf.TaskContext, object: str) -> None:
        await asyncio.sleep(slow_task_s)
        ctx.commit("scene.identified", f"a {object}")

    @agent.on("obs.camera")
    async def on_camera(ctx: sf.Context, change: sf.Change) -> None:
        ctx.spawn(
            identify,
            reads=[change.key],
            survives="interrupt",
            deadline=5,
            object=change.observation["object"],
        )

    return agent


def test_perception_task_commits_only_when_its_read_is_current():
    agent = build_perception_agent(0.3)
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_json({"object": "mug"}, track="camera")
                frames = await frames_until(
                    conn, "task.status", match=lambda f: f["payload"]["state"] == "accepted"
                )
                assert frames[-1]["payload"]["name"].endswith("identify")

                # A newer frame while the task runs makes its result obsolete.
                conn.send_json({"object": "bowl"}, track="camera")
                await frames_until(
                    conn, "task.status", match=lambda f: f["payload"]["state"] == "running"
                )
                conn.send_json({"object": "plate"}, track="camera")
                frames = await frames_until(
                    conn, "task.status", match=lambda f: f["payload"]["state"] == "accepted"
                )
                states = [f["payload"]["state"] for f in frames if f["type"] == "task.status"]
                assert "obsolete" in states

        run(main())


def test_unsupported_required_feature_is_refused():
    agent = sf.Agent("x", sf.models.echo())
    with serve_in_thread(agent) as url:

        async def main():
            with pytest.raises(RuntimeRefused) as e:
                await connect_agent(url, required=["audio.duplex"])
            assert e.value.code == "unsupported_required_feature"

        run(main())


def test_interrupt_stays_fast_while_a_handler_holds_the_gil():
    """A Python handler that blocks its loop and holds the GIL for 2 s must not delay an
    interrupt: the kernel runs on tokio and never waits for Python."""
    agent = sf.Agent("busy", sf.models.echo(delay_ms=50))
    hog: dict[str, float] = {}

    @agent.on("obs.camera")
    async def hog_gil(ctx: sf.Context, change: sf.Change) -> None:
        hog["start"] = time.monotonic()
        while time.monotonic() < hog["start"] + 2.0:  # CPU-bound: holds the GIL, blocks the loop
            pass
        hog["end"] = time.monotonic()

    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_json({"object": "anything"}, track="camera")
                await asyncio.sleep(0.2)  # the hog is now running
                conn.send_text("one two three four five six seven eight nine ten")
                await frames_until(conn, "output.delta")
                started = time.monotonic()
                command = conn.interrupt()
                frames = await frames_until(
                    conn, "command.ack", match=lambda f: f["payload"]["command_id"] == command
                )
                latency = time.monotonic() - started
                assert "start" in hog and "end" not in hog, (
                    "the hog was not running during the interrupt"
                )
                assert any(f["type"] == "output.invalidated" for f in frames)
                assert latency < 0.25, f"interrupt took {latency:.3f}s while the GIL was held"
                return latency

        latency = run(main())
        print(f"interrupt latency with a GIL-holding handler: {latency * 1000:.1f} ms")


def test_playback_ack_reports_the_heard_prefix_on_interrupt():
    agent = sf.Agent("echo", sf.models.echo(delay_ms=200))
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, optional=("task.status", "playback.ack")) as conn:
                assert "playback.ack" in conn.features
                conn.send_text("one two three four five six")
                frames = await frames_until(
                    conn, "output.delta", match=lambda f: f["payload"]["chunk_seq"] == 2
                )
                delta = frames[-1]["payload"]
                cmd = conn.ack_played(delta["output_id"], delta["generation"], 1, 2, confirm=True)
                acked = await frames_until(
                    conn, "command.ack", match=lambda f: f["payload"]["command_id"] == cmd
                )
                assert acked[-1]["payload"]["result"] == {"status": "applied", "played_through": 2}
                conn.interrupt(delta["generation"])
                frames = await frames_until(conn, "output.invalidated")
                inv = frames[-1]["payload"]
                assert inv["last_played_chunk_seq"] == 2
                assert inv["last_sent_chunk_seq"] >= 2

        run(main())


def _pcm(seconds: float, tone: bool, rate: int = 16_000) -> bytes:
    import array
    import math

    n = int(seconds * rate)
    amp = 0.4 * 32767 if tone else 0.0
    return array.array(
        "h", (int(amp * math.sin(2 * math.pi * 220 * i / rate)) for i in range(n))
    ).tobytes()


def test_spoken_turn_goes_through_the_transcriber():
    agent = sf.Agent("voice", sf.models.echo(delay_ms=1))
    heard: list[sf.Utterance] = []

    @agent.transcriber
    async def transcribe(ctx, utterance: sf.Utterance) -> str | None:
        heard.append(utterance)
        return f"heard {utterance.duration:.1f} seconds"

    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, required=("text.control", "audio.input")) as conn:
                mic = conn.open_audio("mic", sample_rate=16_000)
                acked = await frames_until(conn, "command.ack")
                assert acked[-1]["payload"]["result"]["status"] == "opened"
                audio = _pcm(0.4, False) + _pcm(0.8, True) + _pcm(1.0, False)
                chunk = 640  # 20 ms
                for i in range(0, len(audio), chunk):
                    mic.send_pcm(audio[i : i + chunk])
                frames = await frames_until(conn, "output.completed")
                speech = [f["payload"]["state"] for f in frames if f["type"] == "input.speech"]
                assert speech == ["started", "ended"]
                reply = "".join(f["payload"]["text"] for f in frames if f["type"] == "output.delta")
                assert reply == "heard 0.8 seconds"

        run(main())
    assert len(heard) == 1
    u = heard[0]
    assert u.track_id == "mic" and u.sample_rate == 16_000
    assert abs(len(u.pcm) / 2 / 16_000 - (u.duration + 0.3)) < 0.05


MODELS = Path(__file__).resolve().parents[2] / "target" / "models"
SILERO_MODEL = MODELS / "silero_vad_16k_op15.onnx"


def test_silero_needs_a_model_path(monkeypatch):
    monkeypatch.delenv("SEMAFORE_SILERO_MODEL", raising=False)
    with pytest.raises(ValueError, match="SEMAFORE_SILERO_MODEL"):
        sf.vad.silero()
    with pytest.raises(ValueError, match="cannot load"):
        sf.vad.silero("/nonexistent/silero.onnx")


@pytest.mark.skipif(not SILERO_MODEL.exists(), reason="no Silero model (make sdk-models)")
def test_silero_does_not_take_a_steady_tone_for_speech():
    vad = sf.vad.silero(SILERO_MODEL)
    assert repr(vad) == "Vad('silero')"
    agent = sf.Agent("voice", sf.models.echo(delay_ms=1), vad=vad)
    heard: list[sf.Utterance] = []

    @agent.transcriber
    async def transcribe(ctx, utterance: sf.Utterance) -> str | None:
        heard.append(utterance)
        return "heard"

    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, required=("text.control", "audio.input")) as conn:
                mic = conn.open_audio("mic", sample_rate=16_000)
                await frames_until(conn, "command.ack")
                # The tone the energy detector hears as 0.8 s of speech (see above).
                audio = _pcm(0.4, False) + _pcm(0.8, True) + _pcm(1.0, False)
                for i in range(0, len(audio), 640):
                    mic.send_pcm(audio[i : i + 640])
                conn.send_text("done")
                frames = await frames_until(conn, "output.completed")
                assert not [f for f in frames if f["type"] == "input.speech"]

        run(main())
    assert heard == []


def test_transcriber_must_be_async_and_unique():
    agent = sf.Agent("voice", sf.models.echo())
    with pytest.raises(TypeError):
        agent.transcriber(lambda ctx, u: None)

    @agent.transcriber
    async def first(ctx, u):
        return None

    with pytest.raises(ValueError):

        @agent.transcriber
        async def second(ctx, u):
            return None


def test_replies_are_spoken_to_clients_that_ask():
    script = [
        {"kind": "text", "text": "Hello there.", "delay_ms": 2},
        {"kind": "text", "text": " Bye", "delay_ms": 2},
    ]
    agent = sf.Agent(
        "speaker",
        sf.models.fake([script]),
        speech=sf.models.fake_speech(sample_rate=16_000, ms_per_char=10),
    )
    assert agent.speech is not None and agent.speech.sample_rate == 16_000

    with serve_in_thread(agent) as url:

        async def main():
            optional = ("task.status", "audio.output", "playback.ack")
            async with await connect_agent(url, optional=optional) as conn:
                assert conn.audio_output == {
                    "binary_id": 1,
                    "codec": "pcm_s16le",
                    "sample_rate": 16_000,
                    "channels": 1,
                }
                conn.send_text("hi")
                deltas: dict[int, str] = {}
                pcm: dict[int, bytearray] = {}
                ended: set[int] = set()
                completed = False
                while not completed or set(deltas) - ended:
                    frame = await asyncio.wait_for(conn.recv(), 5)
                    assert frame is not None
                    p = frame["payload"]
                    if frame["type"] == "output.delta":
                        deltas[p["chunk_seq"]] = p["text"]
                    elif frame["type"] == "output.completed":
                        completed = True
                    elif frame["type"] == "output.audio":
                        assert p["generation"] == 1 and p["chunk_seq"] not in ended
                        pcm.setdefault(p["chunk_seq"], bytearray()).extend(p["pcm"])
                        if p["last"]:
                            ended.add(p["chunk_seq"])
                assert deltas == {1: "Hello there. ", 2: "Bye"}
                # 10 ms of 16 kHz mono s16 per character.
                assert {c: len(b) for c, b in pcm.items()} == {1: 13 * 320, 2: 3 * 320}
                conn.ack_played("out_1", 1, 1, 2, confirm=True)
                acked = await frames_until(conn, "command.ack")
                assert acked[-1]["payload"]["result"]["status"] == "applied"

            # A text-only client gets no audio from the same agent.
            async with await connect_agent(url) as conn:
                assert conn.audio_output is None
                conn.send_text("hi")
                frames = await frames_until(conn, "output.completed")
                assert all(f["type"] != "output.audio" for f in frames)

            # A client that negotiates Opus gets one Opus packet per frame.
            optional = ("audio.output", "audio.opus")
            async with await connect_agent(url, optional=optional) as conn:
                assert conn.audio_output is not None
                assert conn.audio_output["codec"] == "opus"
                conn.send_text("hi")
                packets: dict[int, list[bytes]] = {}
                done: set[int] = set()
                while done != {1, 2}:
                    frame = await asyncio.wait_for(conn.recv(), 5)
                    assert frame is not None
                    if frame["type"] == "output.audio":
                        p = frame["payload"]
                        assert "pcm" not in p and p["opus"]
                        packets.setdefault(p["chunk_seq"], []).append(p["opus"])
                        if p["last"]:
                            done.add(p["chunk_seq"])
                # 40 ms packets, the tail padded: 130 ms and 30 ms of speech.
                assert {c: len(v) for c, v in packets.items()} == {1: 4, 2: 1}

        run(main())


def test_speech_models_validate_their_format():
    with pytest.raises(ValueError):
        sf.models.fake_speech(sample_rate=1_000)
    s = sf.models.openai_speech(api_key_env=None, sample_rate=22_050)
    assert s.sample_rate == 22_050 and s.name == "gpt-4o-mini-tts"
    with pytest.raises(ValueError):
        sf.models.openai_speech(api_key_env=None, sample_rate=0)


def test_realtime_agent_speaks_and_runs_tools():
    agent = sf.Agent(
        "duplex",
        sf.models.echo(),
        instructions="Find things.",
        realtime=sf.models.fake_realtime(
            [
                {"kind": "tool_call", "name": "lookup", "arguments": {"q": "keys"}},
                {"kind": "say", "text": "On the table.", "ms_per_word": 100},
            ]
        ),
    )
    found: list[str] = []

    @agent.tool
    async def lookup(ctx: sf.Context, q: str) -> str:
        """Find an object."""
        found.append(q)
        return f"a blue {q}"

    assert agent.realtime is not None and agent.realtime.output_rate == 24_000

    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, optional=("audio.output",)) as conn:
                assert conn.audio_output["sample_rate"] == 24_000
                conn.send_text("where are my keys")
                text = ""
                samples = 0
                ended: set[int] = set()
                last_chunk = None
                while last_chunk is None or ended != set(range(1, last_chunk + 1)):
                    frame = await asyncio.wait_for(conn.recv(), 5)
                    assert frame is not None
                    p = frame["payload"]
                    if frame["type"] == "output.delta":
                        text += p["text"]
                    elif frame["type"] == "output.completed":
                        last_chunk = p["last_chunk_seq"]
                    elif frame["type"] == "output.audio":
                        samples += len(p["pcm"]) // 2
                        if p["last"]:
                            ended.add(p["chunk_seq"])
                    elif frame["type"] == "runtime.error":
                        raise AssertionError(frame)
                assert text == "On the table."
                # Three words of 100 ms at 24 kHz.
                assert samples == 3 * 2_400
                assert found == ["keys"]

        run(main())


def test_realtime_models_validate_their_arguments():
    r = sf.models.openai_realtime(api_key_env=None, voice="marin")
    assert r.name == "gpt-realtime" and r.input_rate == 24_000
    with pytest.raises(ValueError):
        sf.models.openai_realtime(api_key_env=None, url="https://api.openai.com/v1/realtime")
    with pytest.raises(ValueError):
        sf.models.fake_realtime([{"kind": "sing"}])
    g = sf.models.gemini_live(api_key_env=None, voice="Kore")
    assert (g.name, g.input_rate, g.output_rate) == ("gemini-4-live", 16_000, 24_000)
    with pytest.raises(ValueError):
        sf.models.gemini_live(api_key_env=None, url="https://example.com")
    v = sf.models.vllm_omni(
        "openbmb/MiniCPM-o-4_5", "ws://127.0.0.1:8091/v1/realtime", engine_revision="0123abc"
    )
    assert (v.name, v.input_rate, v.output_rate) == ("openbmb/MiniCPM-o-4_5", 16_000, 24_000)
    for revision in ("latest", "main", "HEAD", ""):
        with pytest.raises(ValueError):
            sf.models.vllm_omni("m", "ws://h/v1/realtime", engine_revision=revision)
    with pytest.raises(ValueError):
        sf.models.vllm_omni("m", "http://h/v1/realtime", engine_revision="0123abc")
    with pytest.raises(ValueError):
        sf.Agent(
            "both",
            sf.models.echo(),
            speech=sf.models.fake_speech(),
            realtime=sf.models.fake_realtime(),
        )


def test_replay_returns_missed_events_with_their_sequence_numbers():
    agent = sf.Agent("x", sf.models.echo())
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_text("hello there")
                seen = await frames_until(conn, "output.completed")
                conn.replay(0)
                replayed = await frames_until(conn, "command.ack")
                ack = replayed[-1]["payload"]["result"]
                assert ack["status"] == "replayed"
                again = [(f["server_seq"], f["type"]) for f in replayed[:-1]]
                assert again == [(f["server_seq"], f["type"]) for f in seen]
                assert ack["count"] == len(seen)

        run(main())
