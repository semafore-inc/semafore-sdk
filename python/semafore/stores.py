"""Storage for durable actions in any database.

The rules of durable actions (one claim per action, one use per decision, session fences,
expiry) run in the Rust runtime. A backend only stores one JSON document per session and a
table of names, through six calls; see :class:`StoreBackend`. Built in:

* SQLite (a file path) and PostgreSQL (``postgres://``), in Rust: pass the path or URL to
  :class:`semafore.ActionStore`.
* :class:`SqlAlchemyBackend`: MySQL, MariaDB, SQL Server, Oracle, CockroachDB or any other
  SQLAlchemy dialect (``pip install 'semafore[sql]'`` plus the database driver). Any other
  URL given to ``ActionStore`` opens one, e.g. ``"mysql+pymysql://user:pw@host/app"``.

For anything else, write a class with the six methods and check it with
:func:`semafore.testing.check_store_backend` before trusting it with real effects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

__all__ = ["SqlAlchemyBackend", "StoreBackend"]


@runtime_checkable
class StoreBackend(Protocol):
    """What a database must do for durable actions. Every call is atomic on its own.

    Raise any exception when the database cannot answer: the runtime then refuses to
    dispatch (fails closed) rather than guess.
    """

    def load(self, session_id: str) -> tuple[int, bytes] | None:
        """The session's ``(version, document)``, or ``None`` if it was never saved."""
        ...

    def save(
        self,
        session_id: str,
        expected: int | None,
        doc: bytes,
        tenant: str | None,
        next_expiry_ms: int | None,
        unresolved: bool,
    ) -> bool:
        """Stores ``doc`` and its summary only if the version is still ``expected``.

        ``expected=None`` means only if no document exists. The new version is
        ``expected + 1`` (or 1). Returns ``False``, changing nothing, if the version moved.
        """
        ...

    def reserve(self, name: str, session_id: str) -> str:
        """Binds ``name`` to ``session_id`` unless already bound; returns the bound session."""
        ...

    def lookup(self, name: str) -> str | None:
        """The session ``name`` is bound to, if any."""
        ...

    def expiring(self, now_ms: int) -> list[str]:
        """Sessions whose saved ``next_expiry_ms`` is before ``now_ms``."""
        ...

    def unresolved(self, tenant: str) -> list[str]:
        """Sessions of ``tenant`` saved with ``unresolved=True``."""
        ...


class SqlAlchemyBackend:
    """A :class:`StoreBackend` in any database SQLAlchemy 2 supports.

    Creates two tables, ``<prefix>docs`` and ``<prefix>names``, if they do not exist.
    Every call is one short transaction; the compare-and-set is a single conditional
    ``UPDATE`` (or an ``INSERT`` guarded by the primary key), which every SQL database
    applies atomically at its default isolation level.
    """

    def __init__(self, url_or_engine: str | Engine, *, prefix: str = "semafore_") -> None:
        """Connects (``create_engine(url)`` for a URL) and creates the tables."""
        try:
            import sqlalchemy as sa
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "SqlAlchemyBackend needs SQLAlchemy 2: pip install 'semafore[sql]'"
            ) from e
        self._sa = sa
        self.engine = (
            sa.create_engine(url_or_engine, pool_pre_ping=True)
            if isinstance(url_or_engine, str)
            else url_or_engine
        )
        meta = sa.MetaData()
        self._docs = sa.Table(
            f"{prefix}docs",
            meta,
            sa.Column("session_id", sa.String(255), primary_key=True),
            sa.Column("version", sa.BigInteger, nullable=False),
            sa.Column("doc", sa.LargeBinary, nullable=False),
            sa.Column("tenant", sa.String(255)),
            sa.Column("next_expiry", sa.BigInteger),
            sa.Column("unresolved", sa.Boolean, nullable=False),
            sa.Index(f"{prefix}docs_expiry", "next_expiry"),
            sa.Index(f"{prefix}docs_unresolved", "tenant", "unresolved"),
        )
        self._names = sa.Table(
            f"{prefix}names",
            meta,
            sa.Column("name", sa.String(320), primary_key=True),
            sa.Column("session_id", sa.String(255), nullable=False),
        )
        meta.create_all(self.engine, checkfirst=True)

    def load(self, session_id: str) -> tuple[int, bytes] | None:
        """See :meth:`StoreBackend.load`."""
        d = self._docs
        with self.engine.connect() as c:
            row = c.execute(
                self._sa.select(d.c.version, d.c.doc).where(d.c.session_id == session_id)
            ).first()
        return None if row is None else (int(row[0]), bytes(row[1]))

    def save(
        self,
        session_id: str,
        expected: int | None,
        doc: bytes,
        tenant: str | None,
        next_expiry_ms: int | None,
        unresolved: bool,
    ) -> bool:
        """See :meth:`StoreBackend.save`."""
        d = self._docs
        values: dict[str, Any] = {
            "doc": doc,
            "tenant": tenant,
            "next_expiry": next_expiry_ms,
            "unresolved": unresolved,
        }
        if expected is None:
            try:
                with self.engine.begin() as c:
                    c.execute(d.insert().values(session_id=session_id, version=1, **values))
            except self._sa.exc.IntegrityError:
                return False
            return True
        with self.engine.begin() as c:
            done = c.execute(
                d.update()
                .where(d.c.session_id == session_id, d.c.version == expected)
                .values(version=expected + 1, **values)
            )
        return done.rowcount == 1

    def reserve(self, name: str, session_id: str) -> str:
        """See :meth:`StoreBackend.reserve`."""
        try:
            with self.engine.begin() as c:
                c.execute(self._names.insert().values(name=name, session_id=session_id))
        except self._sa.exc.IntegrityError:
            pass
        bound = self.lookup(name)
        if bound is None:
            raise RuntimeError(f"name {name!r} was neither bound nor stored")
        return bound

    def lookup(self, name: str) -> str | None:
        """See :meth:`StoreBackend.lookup`."""
        n = self._names
        with self.engine.connect() as c:
            return c.execute(self._sa.select(n.c.session_id).where(n.c.name == name)).scalar()

    def expiring(self, now_ms: int) -> list[str]:
        """See :meth:`StoreBackend.expiring`."""
        d = self._docs
        return self._sessions(d.c.next_expiry < now_ms)

    def unresolved(self, tenant: str) -> list[str]:
        """See :meth:`StoreBackend.unresolved`."""
        d = self._docs
        return self._sessions(d.c.tenant == tenant, d.c.unresolved.is_(True))

    def _sessions(self, *where: Any) -> list[str]:
        d = self._docs
        q = self._sa.select(d.c.session_id).where(*where).order_by(d.c.session_id)
        with self.engine.connect() as c:
            return [str(s) for s in c.execute(q).scalars()]
