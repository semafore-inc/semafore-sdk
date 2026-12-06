"""Durable-action storage written in Python: the backend test kit and the SQLAlchemy adapter."""

from __future__ import annotations

import asyncio
import os
import threading
import uuid

import pytest
import semafore as sf
from semafore.client import connect_agent
from semafore.stores import SqlAlchemyBackend, StoreBackend
from semafore.testing import check_store_backend, serve_in_thread
from test_actions import (
    KEY_ID,
    OPTS,
    SECRET,
    booking_agent,
    final,
    frames_until,
    propose,
    run,
    sign,
)

sqlalchemy = pytest.importorskip("sqlalchemy")


def fresh() -> dict:
    return {"docs": {}, "names": {}, "lock": threading.Lock()}


class DictBackend:
    """The smallest correct backend: dictionaries behind one lock."""

    def __init__(self, shared: dict | None = None) -> None:
        self.s = shared if shared is not None else fresh()

    def load(self, session_id):
        with self.s["lock"]:
            row = self.s["docs"].get(session_id)
            return None if row is None else (row[0], row[1])

    def save(self, session_id, expected, doc, tenant, next_expiry_ms, unresolved):
        with self.s["lock"]:
            row = self.s["docs"].get(session_id)
            if (row[0] if row else None) != expected:
                return False
            new = 1 if expected is None else expected + 1
            self.s["docs"][session_id] = (new, doc, tenant, next_expiry_ms, unresolved)
            return True

    def reserve(self, name, session_id):
        with self.s["lock"]:
            return self.s["names"].setdefault(name, session_id)

    def lookup(self, name):
        with self.s["lock"]:
            return self.s["names"].get(name)

    def expiring(self, now_ms):
        with self.s["lock"]:
            docs = self.s["docs"].items()
            return sorted(k for k, r in docs if r[3] is not None and r[3] < now_ms)

    def unresolved(self, tenant):
        with self.s["lock"]:
            return sorted(k for k, r in self.s["docs"].items() if r[2] == tenant and r[4])


class IgnoresVersion(DictBackend):
    """Saves blindly: two runtimes could both claim one action."""

    def save(self, session_id, expected, doc, tenant, next_expiry_ms, unresolved):
        with self.s["lock"]:
            old = self.s["docs"].get(session_id)
            new = (old[0] if old else 0) + 1
            self.s["docs"][session_id] = (new, doc, tenant, next_expiry_ms, unresolved)
            return True


def opener(cls):
    shared = fresh()
    return lambda: cls(shared)


def test_a_correct_python_backend_passes_the_kit():
    assert isinstance(DictBackend(), StoreBackend)
    report = check_store_backend(opener(DictBackend))
    assert len(report) == 14
    assert all(v is None for v in report.values()), report


def test_the_kit_catches_a_backend_without_compare_and_set():
    report = check_store_backend(opener(IgnoresVersion))
    assert report["update_needs_current_version"] is not None
    assert any(v is not None for k, v in report.items() if k.startswith("d4_")) or (
        report["no_lost_updates_across_handles"] is not None
    )


def test_a_failing_backend_fails_closed():
    class Down(DictBackend):
        def load(self, session_id):
            raise ConnectionError("database unreachable")

    report = check_store_backend(lambda: Down())
    assert report["load_missing_is_none"] is not None
    assert "database unreachable" in report["load_missing_is_none"]


def test_sqlalchemy_backend_passes_the_kit(tmp_path):
    url = f"sqlite:///{tmp_path / 'kit.db'}"
    report = check_store_backend(lambda: SqlAlchemyBackend(url))
    assert all(v is None for v in report.values()), report


def test_a_sqlalchemy_url_stores_actions_in_that_database(tmp_path):
    url = f"sqlite:///{tmp_path / 'actions.db'}"
    keys = sf.actions.key_config(KEY_ID, SECRET)
    durable = sf.ActionStore(url, tenant="t1", app="a1", decision_keys=keys)
    agent = booking_agent(action_store=durable)
    with serve_in_thread(agent) as served:

        async def main():
            async with await connect_agent(served, **OPTS) as conn:
                proposed = await propose(conn)
                conn.decide(sign(proposed))
                frames = await frames_until(conn, "action.status", match=final)
                assert frames[-1]["payload"]["state"] == "succeeded"
                conn.decide(sign(proposed))  # a second decision changes nothing
                await asyncio.sleep(0.3)
                assert len(agent.applied) == 1

        run(main())
    engine = sqlalchemy.create_engine(url)
    with engine.connect() as c:
        names = c.execute(sqlalchemy.text("SELECT name FROM semafore_names")).scalars().all()
    assert any(n.startswith("action:") for n in names)


def test_path_and_backend_are_exclusive(tmp_path):
    with pytest.raises(ValueError, match="either"):
        sf.ActionStore(tmp_path / "a.db", tenant="t", app="a", backend=DictBackend())


@pytest.mark.skipif(
    not os.environ.get("SEMAFORE_TEST_SQLALCHEMY_URL"),
    reason="set SEMAFORE_TEST_SQLALCHEMY_URL to an empty database (e.g. MySQL) to run",
)
def test_sqlalchemy_backend_passes_the_kit_on_a_server_database():
    url = os.environ["SEMAFORE_TEST_SQLALCHEMY_URL"]
    prefix = f"t{uuid.uuid4().hex[:8]}_"
    engine = sqlalchemy.create_engine(url, pool_pre_ping=True)
    report = check_store_backend(lambda: SqlAlchemyBackend(engine, prefix=prefix))
    assert all(v is None for v in report.values()), report
