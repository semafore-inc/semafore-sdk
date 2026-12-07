"""The browser demo's agent choices: validation, key checks and construction (no network)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import semafore as sf

DEMO = Path(__file__).resolve().parents[2] / "examples/browser_demo"
KEYS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "DEEPGRAM_API_KEY",
    "ELEVENLABS_API_KEY",
    "CARTESIA_API_KEY",
    "SEMAFORE_SILERO_MODEL",
)


def _load() -> ModuleType:
    # agents.py imports its sibling ball_world, as it does when serve.py runs it.
    sys.path.insert(0, str(DEMO))
    spec = importlib.util.spec_from_file_location("demo_agents", DEMO / "agents.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_agents"] = module
    spec.loader.exec_module(module)
    return module


agents = _load()


@pytest.fixture
def no_keys(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_choice_rejects_unknown_names_and_missing_options() -> None:
    with pytest.raises(ValueError, match="mode"):
        agents.LiveChoice(mode="nope")
    with pytest.raises(ValueError, match="chat"):
        agents.LiveChoice(chat="nope")
    with pytest.raises(ValueError, match="speech"):
        agents.LiveChoice(speech="nope")
    with pytest.raises(ValueError, match="--chat-model"):
        agents.LiveChoice(chat="openai")
    with pytest.raises(ValueError, match="--voice"):
        agents.LiveChoice(speech="cartesia")
    # Realtime modes ignore the cascade's options.
    agents.LiveChoice(mode="gemini-live", speech="cartesia")


def test_required_keys_per_mode() -> None:
    assert agents.required_env(agents.LiveChoice()) == (
        "ANTHROPIC_API_KEY",
        "DEEPGRAM_API_KEY",
        "OPENAI_API_KEY",
    )
    both_openai = agents.LiveChoice(chat="openai", chat_model="m")
    assert agents.required_env(both_openai) == ("OPENAI_API_KEY", "DEEPGRAM_API_KEY")
    eleven = agents.LiveChoice(speech="elevenlabs", voice="v")
    assert agents.required_env(eleven)[-1] == "ELEVENLABS_API_KEY"
    assert agents.required_env(agents.LiveChoice(mode="openai-realtime")) == ("OPENAI_API_KEY",)
    assert agents.required_env(agents.LiveChoice(mode="gemini-live")) == ("GEMINI_API_KEY",)


def test_blank_keys_count_as_missing() -> None:
    env = {"ANTHROPIC_API_KEY": "  ", "DEEPGRAM_API_KEY": "x", "OPENAI_API_KEY": "y"}
    assert agents.missing_env(agents.LiveChoice(), env) == ("ANTHROPIC_API_KEY",)


def test_live_agent_names_missing_keys_without_values(no_keys: pytest.MonkeyPatch) -> None:
    no_keys.setenv("DEEPGRAM_API_KEY", "secret-deepgram-value")
    with pytest.raises(RuntimeError) as err:
        agents.live_agent(agents.LiveChoice())
    message = str(err.value)
    assert "ANTHROPIC_API_KEY" in message and "OPENAI_API_KEY" in message
    assert "DEEPGRAM_API_KEY" not in message and "secret-deepgram-value" not in message


def test_cascade_agent_uses_the_chosen_providers(no_keys: pytest.MonkeyPatch) -> None:
    for key in ("ANTHROPIC_API_KEY", "DEEPGRAM_API_KEY", "CARTESIA_API_KEY"):
        no_keys.setenv(key, "test")
    agent = agents.live_agent(agents.LiveChoice(speech="cartesia", voice="voice-1"))
    assert agent.models.fast.name == "claude-opus-5-5"
    assert agent.speech is not None and agent.speech.name.startswith("sonic")
    assert agent.realtime is None and agent.vad is None
    assert agent._transcriber is not None


@pytest.mark.parametrize(
    ("mode", "key", "name"),
    [("openai-realtime", "OPENAI_API_KEY", "gpt-realtime"), ("gemini-live", "GEMINI_API_KEY", "")],
)
def test_realtime_agents(no_keys: pytest.MonkeyPatch, mode: str, key: str, name: str) -> None:
    no_keys.setenv(key, "test")
    agent = agents.live_agent(agents.LiveChoice(mode=mode))
    assert isinstance(agent.realtime, sf.models.Realtime)
    assert agent.speech is None
    assert name in agent.realtime.name


def test_silero_is_used_when_its_model_is_set(no_keys: pytest.MonkeyPatch) -> None:
    assert agents.vad({}) is None
    with pytest.raises(Exception, match="nope.onnx|load|No such file"):
        agents.vad({"SEMAFORE_SILERO_MODEL": "/nope/nope.onnx"})


def test_offline_agent_needs_no_keys(no_keys: pytest.MonkeyPatch) -> None:
    agent = agents.offline_agent()
    assert agent.speech is not None and agent.models.fast.name


ball = sys.modules["ball_world"]


def _ball_x(frame: bytes) -> float:
    """Mean column of the ball's colour in an rgb24 frame."""
    cols = [
        (i // 3) % ball.WIDTH
        for i in range(0, len(frame), 3)
        if frame[i : i + 3] == b"\xf5\xc4\x2b"
    ]
    assert cols, "no ball in the frame"
    return sum(cols) / len(cols)


def test_ball_world_renders_whole_frames_and_reads_actions_defensively() -> None:
    frame = ball.render(b"\x10\x20\x30", ball.WIDTH / 2, ball.HEIGHT / 2, 1)
    assert len(frame) == ball.WIDTH * ball.HEIGHT * 3
    assert abs(_ball_x(frame) - ball.WIDTH / 2) < 1
    edge = ball.render(b"\x10\x20\x30", 0, 0, 1)
    assert len(edge) == len(frame)
    assert ball.steer({"dx": 5, "dy": -0.5}) == (1.0, -0.5)
    assert ball.steer({"dx": "left"}) == (0.0, 0.0)
    assert ball.steer(None) == (0.0, 0.0)
    assert ball.background(7, 1) == ball.background(7, 2)
    assert ball.background(None, 1) != ball.background(None, 2)


def test_offline_agent_streams_the_ball_and_it_follows_actions(no_keys: pytest.MonkeyPatch) -> None:
    import asyncio

    from semafore.client import connect_agent
    from semafore.testing import serve_in_thread

    async def frame_after(conn, pred) -> dict:
        async for f in conn:
            if f["type"] == "world.frame" and pred(f["payload"]):
                return f["payload"]
        raise AssertionError("closed")

    async def main(url: str) -> None:
        async with await connect_agent(url, optional=("world.stream",)) as conn:
            assert conn.world["model"] == "ball"
            assert conn.world["codec"] == "rgb24"
            start = _ball_x((await frame_after(conn, lambda p: True))["data"])
            seq = conn.world_action({"dx": 1, "dy": 0})
            moved = await frame_after(conn, lambda p: p["action_seq"] == seq)
            # Several frames later the ball has moved right.
            for _ in range(5):
                moved = await frame_after(conn, lambda p: True)
            assert _ball_x(moved["data"]) > start + 5
            conn.world_reset(seed=3)
            fresh = await frame_after(conn, lambda p: p["episode"] == 2)
            assert len(fresh["data"]) == ball.WIDTH * ball.HEIGHT * 3

    with serve_in_thread(agents.offline_agent()) as url:
        asyncio.run(asyncio.wait_for(main(url), timeout=30))
