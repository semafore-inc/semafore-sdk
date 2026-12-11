"""Explicit publication and native provider attribution through the real Python binding."""

import semafore as sf
from semafore.client import connect_agent
from semafore.provider import ChatRequest, ProviderContext
from semafore.testing import serve_in_thread
from test_agent import frames_until, run


class Chat(sf.models.ChatProvider):
    name = "context-chat"

    def __init__(self):
        self.requests = []

    async def stream(self, request: ChatRequest):
        self.requests.append(request)
        yield "Hello."


class Speech(sf.models.SpeechProvider):
    name = "context-speech"
    sample_rate = 16_000

    def __init__(self):
        self.contexts = []

    async def synthesize_with_context(self, text, voice, context):
        self.contexts.append(context)
        yield bytes(640)


def test_explicit_publication_and_session_context_are_private_per_session():
    chat = Chat()
    speech = Speech()
    agent = sf.Agent(
        "contexts", sf.models.from_provider(chat), speech=sf.models.from_provider(speech)
    )
    seen = []

    @agent.on("obs.control")
    async def control(ctx: sf.Context, change: sf.Change):
        seen.append(ctx.request_context)
        ctx.commit("private.secret", "not published")
        ctx.publish("state.changed", {"value": change.observation})

    with serve_in_thread(agent) as url:

        async def main():
            ids = []
            for _ in range(2):
                async with await connect_agent(
                    url, required=("text.control", "app.events"), optional=("audio.output",)
                ) as conn:
                    ids.append(conn.session_id)
                    conn.send_json({"mode": "ready"}, track="control")
                    frames = await frames_until(conn, "app.event")
                    publication = frames[-1]
                    assert publication["session_id"] == conn.session_id
                    assert publication["payload"]["topic"] == "state.changed"
                    assert publication["payload"]["data"] == {"value": {"mode": "ready"}}
                    assert "not published" not in str(frames)
                    conn.send_text("hello")
                    await frames_until(conn, "output.completed")
                    # Speech is concurrent with text completion, wait for its final frame.
                    if not speech.contexts or speech.contexts[-1].session_id != conn.session_id:
                        await frames_until(conn, "output.audio")
            return ids

        ids = run(main())
    assert ids[0] != ids[1]
    assert [c.session_id for c in seen] == ids
    assert [r.context.session_id for r in chat.requests] == ids
    assert [c.session_id for c in speech.contexts] == ids
    for r, c in zip(chat.requests, speech.contexts, strict=True):
        assert r.context.generation is not None
        assert r.context.output_id is not None
        assert c == r.context
        assert ids[0] not in str(r.messages) and ids[1] not in str(r.messages)


def test_complete_context_is_optional_and_preserved_for_python_providers():
    chat = Chat()
    model = sf.models.from_provider(chat)
    context = ProviderContext("native-session", generation=3, output_id="out_3")
    assert run(model.complete("hello", context=context)) == "Hello."
    assert chat.requests[-1].context == context
    assert run(model.complete("hello")) == "Hello."
    assert chat.requests[-1].context is None


def test_publish_without_negotiation_refuses_and_does_not_expose_private_context():
    agent = sf.Agent("private", sf.models.echo())
    refusals = []

    @agent.on("obs.control")
    async def control(ctx: sf.Context, change: sf.Change):
        try:
            ctx.publish("state", {"public": True})
        except RuntimeError as e:
            refusals.append(str(e))
        ctx.commit("private.secret", "hidden")

    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url) as conn:
                conn.send_json({}, track="control")
                conn.send_text("hello")
                frames = await frames_until(conn, "output.completed")
                assert all(f["type"] != "app.event" for f in frames)

        run(main())
    assert refusals and "not negotiated" in refusals[0]
