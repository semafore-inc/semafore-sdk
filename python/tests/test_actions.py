"""Durable actions through the Python binding: propose, sign, relay, run once."""

from __future__ import annotations

import asyncio
import time

import pytest
import semafore as sf
from semafore.actions import ActionRejected, Applied, OutcomeUnknown, Permit
from semafore.client import connect_agent
from semafore.testing import serve_in_thread

SECRET = bytes(range(32))
KEY_ID = "backend-1"
ARGS = {"table": 4, "time": "19:30"}


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=30))


async def frames_until(conn, kind: str, *, match=lambda f: True) -> list[dict]:
    out = []
    async for frame in conn:
        out.append(frame)
        if frame["type"] == kind and match(frame):
            return out
    raise AssertionError(f"connection closed before {kind}")


def store(**kw) -> sf.ActionStore:
    keys = sf.actions.key_config(KEY_ID, SECRET)
    return sf.ActionStore.in_memory(tenant="t1", app="a1", decision_keys=keys, **kw)


def booking_agent(
    policy="confirm", *, fail=None, readback=True, window=None, action_store=None
) -> sf.Agent:
    model = sf.models.fake(
        [
            [{"kind": "tool_call", "name": "book_table", "arguments": ARGS}],
            [{"kind": "text", "text": "{tool}"}],
        ]
    )
    agent = sf.Agent("host", model, action_store=action_store or store())
    applied: dict = {}

    @agent.action(policy=policy, idempotency_window=window)
    async def book_table(ctx: sf.actions.ActionContext, table: int, time: str) -> Applied:
        """Books a table."""
        if fail is not None:
            exc = fail.pop(0) if fail else None
            if isinstance(exc, OutcomeUnknown):
                applied[ctx.effect_key] = {"table": table, "time": time}
            if exc is not None:
                raise exc
        applied[ctx.effect_key] = {"table": table, "time": time}
        return Applied({"booked": table}, provider_ref=f"bk-{table}")

    @book_table.readback
    async def _(ctx: sf.actions.ActionContext):
        if not readback:
            raise OutcomeUnknown("no readback")
        return applied.get(ctx.effect_key)

    agent.applied = applied
    return agent


def sign(proposed: dict, *, approve: bool = True, revision: str = "dev") -> str:
    return sf.actions.sign_decision(
        SECRET,
        KEY_ID,
        proposal_id=proposed["proposal_id"],
        digest=proposed["argument_digest"],
        principal="user_9",
        tenant="t1",
        app="a1",
        revision=revision,
        policy_version="confirm-v1",
        approve=approve,
        expires_at_ms=int(time.time() * 1000) + 60_000,
    )


def final(frame: dict) -> bool:
    return frame["payload"]["state"] in ("succeeded", "failed", "unknown", "cancelled")


async def propose(conn) -> dict:
    conn.send_text("book a table for four")
    frames = await frames_until(conn, "action.proposed")
    return frames[-1]["payload"]


OPTS = {"optional": ("task.status", "action.proposal")}


def test_confirmed_action_runs_once_after_a_signed_decision():
    agent = booking_agent()
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, **OPTS) as conn:
                assert "action.proposal" in conn.features
                proposed = await propose(conn)
                assert proposed["arguments"] == ARGS
                assert proposed["argument_digest"] == sf.actions.digest(ARGS)
                assert agent.applied == {}  # nothing runs before the decision
                token = sign(proposed)
                conn.decide(token)
                frames = await frames_until(conn, "action.status", match=final)
                status = frames[-1]["payload"]
                assert status["state"] == "succeeded"
                assert status["result"] == {"booked": 4}
                # Relaying the same decision again changes nothing.
                conn.decide(token)
                await asyncio.sleep(0.3)
                assert len(agent.applied) == 1

        run(main())


def test_tampered_or_rejected_decisions_never_run():
    agent = booking_agent()
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, **OPTS) as conn:
                proposed = await propose(conn)
                conn.decide(sign({**proposed, "argument_digest": sf.actions.digest({"table": 9})}))
                frames = await frames_until(conn, "runtime.error")
                assert frames[-1]["payload"]["code"] == "invalid_decision"
                conn.decide(sign(proposed, revision="other"))
                frames = await frames_until(conn, "runtime.error")
                assert frames[-1]["payload"]["code"] == "invalid_decision"
                conn.decide(sign(proposed, approve=False))
                frames = await frames_until(conn, "action.status", match=final)
                assert frames[-1]["payload"]["state"] in ("cancelled", "failed")
                assert agent.applied == {}

        run(main())


def test_permitted_action_runs_at_once():
    agent = booking_agent(Permit("small-bookings-v1"))
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, **OPTS) as conn:
                conn.send_text("book it")
                frames = await frames_until(conn, "action.status", match=final)
                assert frames[-1]["payload"]["state"] == "succeeded"
                assert len(agent.applied) == 1

        run(main())


def test_a_lost_reply_is_read_back_not_retried():
    agent = booking_agent(Permit("p1"), fail=[OutcomeUnknown("timeout")])
    with serve_in_thread(agent) as url:

        async def main():
            async with await connect_agent(url, **OPTS) as conn:
                conn.send_text("book it")
                frames = await frames_until(conn, "action.status", match=final)
                status = frames[-1]["payload"]
                assert status["state"] == "succeeded"
                assert status["result"] == ARGS  # from the provider's own record
                assert len(agent.applied) == 1

        run(main())


def test_outcomes_follow_rejection_and_readback():
    cases = (
        (ActionRejected("full"), False, "failed"),
        # Unknown outcome, readback unavailable: left for reconciliation.
        (RuntimeError("boom"), False, "unknown"),
        # Unknown outcome, the provider authoritatively has no such effect: failed.
        (RuntimeError("request lost"), True, "failed"),
    )
    for exc, readback, state in cases:
        agent = booking_agent(Permit("p1"), fail=[exc], readback=readback)
        with serve_in_thread(agent) as url:

            async def main(state=state):
                async with await connect_agent(url, **OPTS) as conn:
                    conn.send_text("book it")
                    frames = await frames_until(conn, "action.status", match=final)
                    assert frames[-1]["payload"]["state"] == state

            run(main())


def test_registration_is_checked():
    agent = sf.Agent("x", sf.models.echo())

    with pytest.raises(TypeError):

        @agent.action
        def sync_action(ctx, n: int) -> None: ...

    with pytest.raises(TypeError):
        agent.action(policy="maybe")(_noop)

    with pytest.raises(ValueError):
        Permit("")

    @agent.action(depends_on=["obs.chat"], idempotency_window=60)
    async def ship(ctx, order: str, qty: int = 1) -> None: ...

    spec = ship.spec()
    assert spec["parameters"]["additionalProperties"] is False
    assert spec["parameters"]["required"] == ["order"]
    assert spec["idempotency_window_ms"] == 60_000
    assert spec["policy"] == {"kind": "confirm"}
    with pytest.raises(ValueError, match="already registered"):
        agent.action(name="ship")(_noop)
    with pytest.raises(ValueError, match="action_store"):
        agent._spec(asyncio.new_event_loop())


async def _noop(ctx) -> None: ...


def test_store_configuration_is_validated(tmp_path):
    with pytest.raises(ValueError):
        sf.ActionStore(tmp_path / "a.db", tenant="", app="a")
    with pytest.raises(ValueError):
        sf.ActionStore(tmp_path / "a.db", tenant="t", app="a", decision_keys="nonsense")
    durable = sf.ActionStore(tmp_path / "a.db", tenant="t", app="a", decision_keys="")
    assert not durable.has_decision_keys
    assert (tmp_path / "a.db").exists()
    assert store().has_decision_keys


def test_digest_matches_the_runtime_canonical_form():
    assert sf.actions.digest({"b": 1, "a": [1, {"d": 2, "c": 3}]}) == sf.actions.digest(
        {"a": [1, {"c": 3, "d": 2}], "b": 1}
    )
    assert sf.actions.digest({"a": 1}).startswith("sha256:015abd7f")


def test_a_postgres_url_opens_the_postgres_store_and_fails_closed() -> None:
    # Nothing listens on port 1: the URL is routed to PostgreSQL, which refuses to start
    # without its database instead of falling back to a local file.
    with pytest.raises(RuntimeError, match="action store unavailable"):
        sf.ActionStore(
            "postgres://nobody@127.0.0.1:1/none?sslmode=disable&connect_timeout=2",
            tenant="t",
            app="a",
        )
